//! Gate N0 (Plan N): native-expert (NVFP4, MXFP8) and exact dense BF16 kernels, plus thin
//! wrappers over the production `T4`/`T8` routed projection kernels so a microbench can time
//! both in the same run. Microbench and correctness surface only; no engine path calls these yet.
//!
//! Formats (raw release layout, no re-layout needed):
//! - NVFP4 `[E, N, K]`: codes `N * K / 2` bytes per expert (low nibble = even k), E4M3 scales
//!   `N * K / 16` bytes per expert, FP32 `g` per expert matrix.
//! - MXFP8 `[E, N, K]`: E4M3 codes `N * K` bytes per expert, E8M0 scales `N * K / 32` bytes per
//!   expert; the prefill half path also needs `rexp[E, N]`, the per-row largest E8M0 byte
//!   (derived losslessly, see `hrnax_ref::native::mxfp8_row_max_exp`).
//! - Dense BF16 `[N, K]` bits.

use gpu_rt::{Arg, Backend, Elem, PipelineHints, TemplateValue, View};
use hrnax_format::Tier;

use crate::api::{HrnaxKernels, check_view};
use crate::defs;
use crate::error::{KernelError, Result};
use crate::routed::{MAX_EXPERTS, MAX_TOPK};

/// The release's native expert formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeFmt {
    NvFp4,
    MxFp8,
}

impl NativeFmt {
    pub fn name(self) -> &'static str {
        match self {
            NativeFmt::NvFp4 => "NVFP4",
            NativeFmt::MxFp8 => "MXFP8",
        }
    }
    /// Code bytes per row of `k` weights.
    pub fn row_bytes(self, k: u32) -> u64 {
        match self {
            NativeFmt::NvFp4 => u64::from(k) / 2,
            NativeFmt::MxFp8 => u64::from(k),
        }
    }
    /// Scale bytes per row of `k` weights.
    pub fn scale_row_bytes(self, k: u32) -> u64 {
        match self {
            NativeFmt::NvFp4 => u64::from(k) / 16,
            NativeFmt::MxFp8 => u64::from(k) / 32,
        }
    }
    /// All bytes read per weight row (codes + block scales; NVFP4's 4-byte `g` per matrix excluded).
    pub fn bytes_per_row(self, k: u32) -> u64 {
        self.row_bytes(k) + self.scale_row_bytes(k)
    }
}

/// One stacked native expert matrix bank on device (`gate_up` or `down` of every expert).
pub struct NativeExpertMat<B: Backend> {
    pub fmt: NativeFmt,
    pub experts: u32,
    /// Output rows per expert (`2 * inter` for `gate_up`, gate on even rows).
    pub n: u32,
    /// Input width.
    pub k: u32,
    /// `Elem::U8` codes.
    pub w: View<B>,
    /// `Elem::U8` block scales.
    pub sc: View<B>,
    /// NVFP4 only: `Elem::F32`, `[E]`.
    pub g: Option<View<B>>,
    /// MXFP8 only (prefill): `Elem::U8`, `[E * n]`, per-row largest E8M0 byte.
    pub rexp: Option<View<B>>,
}

impl<B: Backend> NativeExpertMat<B> {
    pub fn check(&self) -> Result<()> {
        let step = match self.fmt {
            NativeFmt::NvFp4 => 128,
            NativeFmt::MxFp8 => 128,
        };
        if self.experts == 0 || self.n == 0 || self.k == 0 || !self.k.is_multiple_of(step) {
            return Err(KernelError::Shape(format!(
                "native expert bank {}: experts={} n={} k={} (k must be a multiple of {step})",
                self.fmt.name(),
                self.experts,
                self.n,
                self.k
            )));
        }
        let rows = u64::from(self.experts) * u64::from(self.n);
        check_view("w", &self.w, Elem::U8, rows * self.fmt.row_bytes(self.k))?;
        check_view(
            "sc",
            &self.sc,
            Elem::U8,
            rows * self.fmt.scale_row_bytes(self.k),
        )?;
        match self.fmt {
            NativeFmt::NvFp4 => match &self.g {
                Some(g) => check_view("g", g, Elem::F32, u64::from(self.experts))?,
                None => return Err(KernelError::Shape("NVFP4 bank needs g".into())),
            },
            NativeFmt::MxFp8 => {
                if let Some(r) = &self.rexp {
                    check_view("rexp", r, Elem::U8, rows)?;
                }
            }
        }
        Ok(())
    }

    /// Bytes of one expert's matrix (codes + scales).
    pub fn expert_bytes(&self) -> u64 {
        u64::from(self.n) * self.fmt.bytes_per_row(self.k)
    }
}

/// Decode bucket tables from `moe_bucket_plan`.
pub struct N0Buckets<B: Backend> {
    pub b_exp: View<B>,
    pub b_cnt: View<B>,
    pub b_rows: View<B>,
    pub b_slots: View<B>,
    pub cap: u32,
    pub nslots: u32,
}

/// Prefill tile tables from `moe_tile_plan`.
pub struct N0Tiles<B: Backend> {
    pub tile_exp: View<B>,
    pub tile_off: View<B>,
    pub tile_len: View<B>,
    pub inv_ord: View<B>,
    pub max_tiles: u32,
    pub tm: u32,
}

/// Prefill tile configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct N0PrefillCfg {
    /// 16, 32, 64 or 128 (also the tile plan's TM).
    pub tm: u32,
    pub tn: u32,
    /// K chunk staged per matmul2d (multiple of 32, divides K).
    pub tk: u32,
    pub nsg: u32,
    /// Double-buffered threadgroup tile (one barrier per chunk) vs single buffer (two barriers,
    /// half the threadgroup memory).
    pub db: bool,
    /// Weights per threadgroup decode item: 32, or 16 (all threads busy on narrow tiles).
    pub seg: u32,
    /// NVFP4 only: store `code × scale × 2^-14` (half subnormals for small values) and fold
    /// `2^14` into `g` — one multiply per pair fewer; needs exact subnormal handling in matmul2d
    /// (verified by the oracle tests). Requires `seg == 16`. For [`Self::n0_copy_prefill`] it
    /// selects the no-load ceiling instead (tile left at zero; output meaningless).
    pub tiny: bool,
}

/// Tile table length for `nslots` sorted slots over `experts` with tile height `tm`.
pub fn n0_max_tiles(nslots: u32, experts: u32, tm: u32) -> u32 {
    nslots.min(nslots.div_ceil(tm) + experts)
}

fn tw_check(tw: Elem) -> Result<()> {
    match tw {
        Elem::F16 | Elem::BF16 => Ok(()),
        e => Err(KernelError::BadInputType(e)),
    }
}

impl<B: Backend> HrnaxKernels<B> {
    /// Native expert decode, M=1 gathered: `out[slot, :] = W_{ids[slot]} · x[in]` with
    /// `in = slot` when `in_is_slot` (down) else 0 (gate_up). `x` may be `F16` or `F32`.
    /// `half_inner` selects the half-precision 16-weight inner sum variant (NVFP4 + F16 only).
    #[allow(clippy::too_many_arguments)]
    pub fn n0_expert_m1(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x: &View<B>,
        ids: &View<B>,
        topk: u32,
        in_is_slot: bool,
        half_inner: bool,
        out: &View<B>,
    ) -> Result<()> {
        mat.check()?;
        if topk == 0 || topk > MAX_TOPK {
            return Err(KernelError::BadTopk(topk));
        }
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        let in_rows = if in_is_slot { topk } else { 1 };
        check_view("x", x, x.elem, u64::from(in_rows) * u64::from(mat.k))?;
        check_view("ids", ids, Elem::U32, u64::from(topk))?;
        check_view("out", out, Elem::F32, u64::from(topk) * u64::from(mat.n))?;
        if half_inner && (mat.fmt != NativeFmt::NvFp4 || x.elem != Elem::F16) {
            return Err(KernelError::Shape(
                "half inner sum is an NVFP4 F16-input variant".into(),
            ));
        }
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match mat.fmt {
            NativeFmt::NvFp4 => (defs::FAM_N0_NV_M1_ROW, defs::n0_nv_m1_row),
            NativeFmt::MxFp8 => (defs::FAM_N0_MX_M1_ROW, defs::n0_mx_m1_row),
        };
        let mut ins = vec![(x.elem, false), (Elem::U8, false), (Elem::U8, false)];
        let mut args = vec![Arg::Buf(x), Arg::Buf(&mat.w), Arg::Buf(&mat.sc)];
        if let (NativeFmt::NvFp4, Some(g)) = (mat.fmt, &mat.g) {
            ins.push((Elem::F32, false));
            args.push(Arg::Buf(g));
        }
        ins.push((Elem::U32, false));
        ins.push((Elem::I32, true));
        args.push(Arg::Buf(ids));
        args.push(Arg::scalar_i32(mat.n as i32));
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("K_DIM", TemplateValue::Int(mat.k as i32)),
                ("IN_IS_SLOT", TemplateValue::Bool(in_is_slot)),
                ("HI", TemplateValue::Bool(half_inner)),
                ("XT", TemplateValue::Type(x.elem)),
            ],
            &ins,
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &args,
            &[out],
            [mat.n.div_ceil(16) * 128, topk, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// GPU bucket plan (the production `moe_bucket_plan`) for `nslots = rows * topk` slots,
    /// into scratch views retained by `batch`.
    pub fn n0_bucket_plan(
        &self,
        batch: &mut B::Batch,
        ids: &View<B>,
        rows: u32,
        topk: u32,
        experts: u32,
        cap: u32,
    ) -> Result<N0Buckets<B>> {
        let ns = u64::from(rows * topk);
        let bk = N0Buckets {
            b_exp: self.scratch(batch, Elem::U32, ns)?,
            b_cnt: self.scratch(batch, Elem::U32, ns)?,
            b_rows: self.scratch(batch, Elem::U32, ns * u64::from(cap))?,
            b_slots: self.scratch(batch, Elem::U32, ns * u64::from(cap))?,
            cap,
            nslots: rows * topk,
        };
        self.n0_bucket_plan_into(batch, ids, topk, experts, &bk)?;
        Ok(bk)
    }

    /// GPU bucket plan emitting two indirect dispatch triples (`[n_tiles_gu, active, 1]` at byte
    /// offset `0` and `[n_tiles_dn, active, 1]` at byte offset `12`) into a 6-`u32` scratch view.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn n0_bucket_plan_indirect(
        &self,
        batch: &mut B::Batch,
        ids: &View<B>,
        rows: u32,
        topk: u32,
        experts: u32,
        cap: u32,
        n_tiles_gu: u32,
        n_tiles_dn: u32,
    ) -> Result<(N0Buckets<B>, View<B>)> {
        if experts == 0 || experts > MAX_EXPERTS {
            return Err(KernelError::TooManyExperts(experts));
        }
        if !matches!(cap, 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(KernelError::Shape(format!("bucket cap {cap}")));
        }
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        let bk = N0Buckets {
            b_exp: self.scratch(batch, Elem::U32, ns)?,
            b_cnt: self.scratch(batch, Elem::U32, ns)?,
            b_rows: self.scratch(batch, Elem::U32, ns * u64::from(cap))?,
            b_slots: self.scratch(batch, Elem::U32, ns * u64::from(cap))?,
            cap,
            nslots,
        };
        let ind_args = self.scratch(batch, Elem::U32, 6)?;
        check_view("ids", ids, Elem::U32, ns)?;
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_BUCKET_PLAN_IND,
            None,
            defs::moe_bucket_plan_ind,
            &[("CAP", TemplateValue::Int(cap as i32))],
            &[
                (Elem::U32, false),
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
            defs::FAM_MOE_BUCKET_PLAN,
            &pipe,
            &[
                Arg::Buf(ids),
                Arg::scalar_u32(nslots),
                Arg::scalar_u32(topk),
                Arg::scalar_u32(experts),
                Arg::scalar_u32(n_tiles_gu),
                Arg::scalar_u32(n_tiles_dn),
            ],
            &[&bk.b_exp, &bk.b_cnt, &bk.b_rows, &bk.b_slots, &ind_args],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        Ok((bk, ind_args))
    }

    /// [`Self::n0_bucket_plan`] into caller-owned views (`bk.cap`, `bk.nslots` set by the caller).
    pub fn n0_bucket_plan_into(
        &self,
        batch: &mut B::Batch,
        ids: &View<B>,
        topk: u32,
        experts: u32,
        bk: &N0Buckets<B>,
    ) -> Result<()> {
        if experts == 0 || experts > MAX_EXPERTS {
            return Err(KernelError::TooManyExperts(experts));
        }
        let cap = bk.cap;
        if !matches!(cap, 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(KernelError::Shape(format!("bucket cap {cap}")));
        }
        let nslots = bk.nslots;
        let ns = u64::from(nslots);
        check_view("ids", ids, Elem::U32, ns)?;
        check_view("b_exp", &bk.b_exp, Elem::U32, ns)?;
        check_view("b_cnt", &bk.b_cnt, Elem::U32, ns)?;
        check_view("b_rows", &bk.b_rows, Elem::U32, ns * u64::from(cap))?;
        check_view("b_slots", &bk.b_slots, Elem::U32, ns * u64::from(cap))?;
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_BUCKET_PLAN,
            None,
            defs::moe_bucket_plan,
            &[("CAP", TemplateValue::Int(cap as i32))],
            &[
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::U32, Elem::U32, Elem::U32, Elem::U32],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_BUCKET_PLAN,
            &pipe,
            &[
                Arg::Buf(ids),
                Arg::scalar_u32(nslots),
                Arg::scalar_u32(topk),
                Arg::scalar_u32(experts),
            ],
            &[&bk.b_exp, &bk.b_cnt, &bk.b_rows, &bk.b_slots],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    /// Native expert decode/verify, bucketed: `gate_up` reads `x[row]` (`in_is_slot = false`),
    /// `down` reads `x[slot]`; outputs go to `out[slot, :]`.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_expert_bucket(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x: &View<B>,
        bk: &N0Buckets<B>,
        in_is_slot: bool,
        half_inner: bool,
        out: &View<B>,
    ) -> Result<()> {
        let b_in = if in_is_slot { &bk.b_slots } else { &bk.b_rows };
        self.n0_bucket_launch(
            batch,
            mat,
            x,
            [&bk.b_exp, &bk.b_cnt, b_in, &bk.b_slots],
            bk.nslots,
            bk.cap,
            half_inner,
            out,
        )
    }

    /// [`Self::n0_expert_bucket`] over borrowed bucket tables `[b_exp, b_cnt, b_in, b_out]`
    /// (from `moe_bucket_plan` or the router's fused planner, `CAP = cap`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn n0_bucket_launch(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x: &View<B>,
        tables: [&View<B>; 4],
        nslots: u32,
        cap: u32,
        half_inner: bool,
        out: &View<B>,
    ) -> Result<()> {
        self.n0_bucket_launch_lim(batch, mat, x, tables, nslots, cap, half_inner, 0, out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn n0_bucket_launch_lim(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x: &View<B>,
        tables: [&View<B>; 4],
        nslots: u32,
        cap: u32,
        half_inner: bool,
        nax_min_cnt: u32,
        out: &View<B>,
    ) -> Result<()> {
        mat.check()?;
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        if !x.len.is_multiple_of(u64::from(mat.k)) {
            return Err(KernelError::ViewMismatch {
                what: "x",
                detail: format!("{} x {:?}", x.len, x.elem),
            });
        }
        if !matches!(cap, 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(KernelError::Shape(format!("bucket cap {cap}")));
        }
        check_view("out", out, Elem::F32, u64::from(nslots) * u64::from(mat.n))?;
        if half_inner && (mat.fmt != NativeFmt::NvFp4 || x.elem != Elem::F16) {
            return Err(KernelError::Shape(
                "half inner sum is an NVFP4 F16-input variant".into(),
            ));
        }
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match mat.fmt {
            NativeFmt::NvFp4 => (defs::FAM_N0_NV_BUCKET_ROW, defs::n0_nv_bucket_row),
            NativeFmt::MxFp8 => (defs::FAM_N0_MX_BUCKET_ROW, defs::n0_mx_bucket_row),
        };
        let mut ins = vec![(x.elem, false), (Elem::U8, false), (Elem::U8, false)];
        let mut args = vec![Arg::Buf(x), Arg::Buf(&mat.w), Arg::Buf(&mat.sc)];
        if let (NativeFmt::NvFp4, Some(g)) = (mat.fmt, &mat.g) {
            ins.push((Elem::F32, false));
            args.push(Arg::Buf(g));
        }
        for v in tables {
            ins.push((Elem::U32, false));
            args.push(Arg::Buf(v));
        }
        ins.push((Elem::I32, true));
        args.push(Arg::scalar_i32(mat.n as i32));
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("K_DIM", TemplateValue::Int(mat.k as i32)),
                ("MAX_CNT", TemplateValue::Int(cap as i32)),
                ("HI", TemplateValue::Bool(half_inner)),
                ("XT", TemplateValue::Type(x.elem)),
                ("NAX_MIN_CNT", TemplateValue::Int(nax_min_cnt as i32)),
            ],
            &ins,
            &[Elem::F32],
        )?;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &args,
            &[out],
            [mat.n.div_ceil(16) * 128, nslots, 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn n0_bucket_nax_launch(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x_hot: &View<B>,
        b_exp: &View<B>,
        b_out: &View<B>,
        hot_bi: &View<B>,
        hot_off: &View<B>,
        hot_cnt: &View<B>,
        cap: u32,
        max_hot: u32,
        nslots: u32,
        passes: u32,
        cfg: N0PrefillCfg,
        out: &View<B>,
    ) -> Result<()> {
        mat.check()?;
        let tw = x_hot.elem;
        tw_check(tw)?;
        let (fam, def_fn, extra): (&'static str, fn() -> gpu_rt::KernelDef, &View<B>) =
            match mat.fmt {
                NativeFmt::NvFp4 => (
                    defs::FAM_N0_NV_BUCKET_NAX,
                    defs::n0_nv_bucket_nax,
                    mat.g
                        .as_ref()
                        .ok_or_else(|| KernelError::Shape("NVFP4 needs g".into()))?,
                ),
                NativeFmt::MxFp8 => (
                    defs::FAM_N0_MX_BUCKET_NAX,
                    defs::n0_mx_bucket_nax,
                    mat.rexp
                        .as_ref()
                        .ok_or_else(|| KernelError::Shape("MXFP8 prefill needs rexp".into()))?,
                ),
            };
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("CAP", TemplateValue::Int(cap as i32)),
                ("TW", TemplateValue::Type(tw)),
                ("TN", TemplateValue::Int(cfg.tn as i32)),
                ("TK", TemplateValue::Int(cfg.tk as i32)),
                ("NSG", TemplateValue::Int(cfg.nsg as i32)),
                ("DB", TemplateValue::Bool(cfg.db)),
                ("SEG", TemplateValue::Int(cfg.seg as i32)),
                ("TINY", TemplateValue::Bool(cfg.tiny)),
                ("PASSES", TemplateValue::Int(passes as i32)),
            ],
            &[
                (tw, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (extra.elem, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let tg = cfg.nsg * 32;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(x_hot),
                Arg::Buf(&mat.w),
                Arg::Buf(&mat.sc),
                Arg::Buf(extra),
                Arg::Buf(b_exp),
                Arg::Buf(b_out),
                Arg::Buf(hot_bi),
                Arg::Buf(hot_off),
                Arg::Buf(hot_cnt),
                Arg::scalar_i32(mat.n as i32),
                Arg::scalar_i32(mat.k as i32),
                Arg::scalar_i32(nslots as i32),
            ],
            &[out],
            [max_hot * tg, mat.n.div_ceil(cfg.tn), 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Prefill tile tables (the production `moe_tile_plan`) for host-sorted slots, into scratch
    /// views retained by `batch`.
    pub fn n0_tile_plan(
        &self,
        batch: &mut B::Batch,
        sids: &View<B>,
        ord: &View<B>,
        nslots: u32,
        experts: u32,
        tm: u32,
    ) -> Result<N0Tiles<B>> {
        let max_tiles = n0_max_tiles(nslots, experts, tm);
        let mt = u64::from(max_tiles);
        let tiles = N0Tiles {
            tile_exp: self.scratch(batch, Elem::U32, mt)?,
            tile_off: self.scratch(batch, Elem::U32, mt)?,
            tile_len: self.scratch(batch, Elem::U32, mt)?,
            inv_ord: self.scratch(batch, Elem::U32, u64::from(nslots))?,
            max_tiles,
            tm,
        };
        self.n0_tile_plan_into(batch, sids, ord, nslots, experts, &tiles)?;
        Ok(tiles)
    }

    /// [`Self::n0_tile_plan`] into caller-owned views (`max_tiles` from [`n0_max_tiles`]).
    pub fn n0_tile_plan_into(
        &self,
        batch: &mut B::Batch,
        sids: &View<B>,
        ord: &View<B>,
        nslots: u32,
        experts: u32,
        tiles: &N0Tiles<B>,
    ) -> Result<()> {
        if experts == 0 || experts > MAX_EXPERTS {
            return Err(KernelError::TooManyExperts(experts));
        }
        check_view("sids", sids, Elem::U32, u64::from(nslots))?;
        check_view("ord", ord, Elem::I32, u64::from(nslots))?;
        let max_tiles = tiles.max_tiles;
        let mt = u64::from(max_tiles);
        if max_tiles != n0_max_tiles(nslots, experts, tiles.tm) {
            return Err(KernelError::Shape("tile table size".into()));
        }
        check_view("tile_exp", &tiles.tile_exp, Elem::U32, mt)?;
        check_view("tile_off", &tiles.tile_off, Elem::U32, mt)?;
        check_view("tile_len", &tiles.tile_len, Elem::U32, mt)?;
        check_view("inv_ord", &tiles.inv_ord, Elem::U32, u64::from(nslots))?;
        let pipe = self.pipes.pipe(
            defs::FAM_MOE_TILE_PLAN,
            None,
            defs::moe_tile_plan,
            &[("TM", TemplateValue::Int(tiles.tm as i32))],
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
            &pipe,
            &[
                Arg::Buf(sids),
                Arg::Buf(ord),
                Arg::scalar_u32(nslots),
                Arg::scalar_u32(experts),
                Arg::scalar_u32(max_tiles),
            ],
            &[
                &tiles.tile_exp,
                &tiles.tile_off,
                &tiles.tile_len,
                &tiles.inv_ord,
            ],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    fn n0_check_cfg(cfg: N0PrefillCfg, k: u32, tiles_tm: u32) -> Result<()> {
        let ok = matches!(cfg.tm, 16 | 32 | 64 | 128)
            && cfg.tm == tiles_tm
            && matches!(cfg.tn, 16 | 32 | 64 | 128)
            && cfg.tk >= 32
            && cfg.tk.is_multiple_of(32)
            && k.is_multiple_of(cfg.tk)
            && matches!(cfg.nsg, 1 | 2 | 4 | 8)
            && matches!(cfg.seg, 16 | 32)
            && (!cfg.tiny || cfg.seg == 16)
            && cfg.tk.is_multiple_of(cfg.seg)
            && (if cfg.db { 2 } else { 1 }) * cfg.tn * cfg.tk * 2 <= 32 * 1024;
        if ok {
            Ok(())
        } else {
            Err(KernelError::Shape(format!(
                "n0 prefill cfg {cfg:?} (k={k}, tile plan TM={tiles_tm})"
            )))
        }
    }

    /// Native expert sorted prefill (single activation plane): threadgroup decode to
    /// `x_sorted.elem` (half or bfloat) + break-free matmul2d per K chunk.
    /// `out_sorted[slot, :]` in sorted slot order (F32).
    #[allow(clippy::too_many_arguments)]
    pub fn n0_expert_prefill(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x_sorted: &View<B>,
        tiles: &N0Tiles<B>,
        nslots: u32,
        cfg: N0PrefillCfg,
        out_sorted: &View<B>,
    ) -> Result<()> {
        self.n0_expert_prefill_planes(batch, mat, x_sorted, tiles, nslots, 1, cfg, out_sorted)
    }

    /// Multi-plane native expert sorted prefill: decodes each `TK` weight chunk once into
    /// threadgroup memory, then accumulates `passes` (`1..=3`) activation planes from
    /// `x_sorted [passes, nslots, k]` into the same FP32 cooperative accumulator.
    /// `passes = 2` on `half` gives 22-bit precision; `passes = 3` on `bfloat` is exact FP32.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_expert_prefill_planes(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x_sorted: &View<B>,
        tiles: &N0Tiles<B>,
        nslots: u32,
        passes: u32,
        cfg: N0PrefillCfg,
        out_sorted: &View<B>,
    ) -> Result<()> {
        mat.check()?;
        let tw = x_sorted.elem;
        tw_check(tw)?;
        if !matches!(passes, 1..=3) {
            return Err(KernelError::Shape(format!(
                "n0 prefill passes={passes} not in 1..=3"
            )));
        }
        Self::n0_check_cfg(cfg, mat.k, tiles.tm)?;
        if cfg.tiny && mat.fmt != NativeFmt::NvFp4 {
            return Err(KernelError::Shape("tiny tiles are an NVFP4 option".into()));
        }
        check_view(
            "x_sorted",
            x_sorted,
            tw,
            u64::from(passes) * u64::from(nslots) * u64::from(mat.k),
        )?;
        check_view(
            "out_sorted",
            out_sorted,
            Elem::F32,
            u64::from(nslots) * u64::from(mat.n),
        )?;
        let (fam, def_fn, extra): (&'static str, fn() -> gpu_rt::KernelDef, &View<B>) =
            match mat.fmt {
                NativeFmt::NvFp4 => (
                    defs::FAM_N0_NV_PREFILL_TG,
                    defs::n0_nv_prefill_tg,
                    mat.g
                        .as_ref()
                        .ok_or_else(|| KernelError::Shape("NVFP4 needs g".into()))?,
                ),
                NativeFmt::MxFp8 => (
                    defs::FAM_N0_MX_PREFILL_TG,
                    defs::n0_mx_prefill_tg,
                    mat.rexp
                        .as_ref()
                        .ok_or_else(|| KernelError::Shape("MXFP8 prefill needs rexp".into()))?,
                ),
            };
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("TW", TemplateValue::Type(tw)),
                ("TM", TemplateValue::Int(cfg.tm as i32)),
                ("TN", TemplateValue::Int(cfg.tn as i32)),
                ("TK", TemplateValue::Int(cfg.tk as i32)),
                ("NSG", TemplateValue::Int(cfg.nsg as i32)),
                ("DIRECT", TemplateValue::Bool(false)),
                ("DB", TemplateValue::Bool(cfg.db)),
                ("SEG", TemplateValue::Int(cfg.seg as i32)),
                ("TINY", TemplateValue::Bool(cfg.tiny)),
                ("PASSES", TemplateValue::Int(passes as i32)),
            ],
            &[
                (tw, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (extra.elem, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let tg = cfg.nsg * 32;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(x_sorted),
                Arg::Buf(&mat.w),
                Arg::Buf(&mat.sc),
                Arg::Buf(extra),
                Arg::Buf(&tiles.tile_exp),
                Arg::Buf(&tiles.tile_off),
                Arg::Buf(&tiles.tile_len),
                Arg::scalar_i32(mat.n as i32),
                Arg::scalar_i32(mat.k as i32),
                Arg::scalar_i32(nslots as i32),
            ],
            &[out_sorted],
            [tiles.max_tiles * tg, mat.n.div_ceil(cfg.tn), 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Register-fused native expert sorted prefill `gate_up` + soft-capped SwiGLU + multi-plane
    /// split directly into `mid_out [mid_passes, nslots, mat.n / 2]` (`F16` or `BF16`).
    /// Eliminates the `gu [nslots, 2*inter]` F32 scratch buffer and separate `native_mid_planes`
    /// launch while remaining 0-ULP bit-identical to unfused `n0_expert_prefill_planes` +
    /// `native_mid_planes` at the same tile configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_expert_prefill_gumid(
        &self,
        batch: &mut B::Batch,
        mat: &NativeExpertMat<B>,
        x_sorted: &View<B>,
        tiles: &N0Tiles<B>,
        nslots: u32,
        passes: u32,
        mid_passes: u32,
        gate_cap: f32,
        up_cap: f32,
        cfg: N0PrefillCfg,
        mid_out: &View<B>,
    ) -> Result<()> {
        mat.check()?;
        let tw = x_sorted.elem;
        let mid_t = mid_out.elem;
        tw_check(tw)?;
        tw_check(mid_t)?;
        if !matches!(passes, 1..=3) || !matches!(mid_passes, 1..=3) {
            return Err(KernelError::Shape(format!(
                "n0 prefill gumid passes={passes} mid_passes={mid_passes}"
            )));
        }
        if !mat.n.is_multiple_of(2) || !cfg.tn.is_multiple_of(4) {
            return Err(KernelError::Shape(format!(
                "n0 prefill gumid n={} tn={}",
                mat.n, cfg.tn
            )));
        }
        Self::n0_check_cfg(cfg, mat.k, tiles.tm)?;
        if cfg.tiny && mat.fmt != NativeFmt::NvFp4 {
            return Err(KernelError::Shape("tiny tiles are an NVFP4 option".into()));
        }
        check_view(
            "x_sorted",
            x_sorted,
            tw,
            u64::from(passes) * u64::from(nslots) * u64::from(mat.k),
        )?;
        let inter = mat.n / 2;
        check_view(
            "mid_out",
            mid_out,
            mid_t,
            u64::from(mid_passes) * u64::from(nslots) * u64::from(inter),
        )?;
        let (fam, def_fn, extra): (&'static str, fn() -> gpu_rt::KernelDef, &View<B>) =
            match mat.fmt {
                NativeFmt::NvFp4 => (
                    defs::FAM_N0_NV_PREFILL_GUMID,
                    defs::n0_nv_prefill_gumid,
                    mat.g
                        .as_ref()
                        .ok_or_else(|| KernelError::Shape("NVFP4 needs g".into()))?,
                ),
                NativeFmt::MxFp8 => (
                    defs::FAM_N0_MX_PREFILL_GUMID,
                    defs::n0_mx_prefill_gumid,
                    mat.rexp
                        .as_ref()
                        .ok_or_else(|| KernelError::Shape("MXFP8 prefill needs rexp".into()))?,
                ),
            };
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[
                ("TW", TemplateValue::Type(tw)),
                ("MidT", TemplateValue::Type(mid_t)),
                ("TM", TemplateValue::Int(cfg.tm as i32)),
                ("TN", TemplateValue::Int(cfg.tn as i32)),
                ("TK", TemplateValue::Int(cfg.tk as i32)),
                ("NSG", TemplateValue::Int(cfg.nsg as i32)),
                ("DB", TemplateValue::Bool(cfg.db)),
                ("SEG", TemplateValue::Int(cfg.seg as i32)),
                ("TINY", TemplateValue::Bool(cfg.tiny)),
                ("PASSES", TemplateValue::Int(passes as i32)),
                ("MID_PASSES", TemplateValue::Int(mid_passes as i32)),
            ],
            &[
                (tw, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (extra.elem, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[mid_t],
        )?;
        let tg = cfg.nsg * 32;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(x_sorted),
                Arg::Buf(&mat.w),
                Arg::Buf(&mat.sc),
                Arg::Buf(extra),
                Arg::Buf(&tiles.tile_exp),
                Arg::Buf(&tiles.tile_off),
                Arg::Buf(&tiles.tile_len),
                Arg::scalar_i32(mat.n as i32),
                Arg::scalar_i32(mat.k as i32),
                Arg::scalar_i32(nslots as i32),
                Arg::scalar_f32(gate_cap),
                Arg::scalar_f32(up_cap),
            ],
            &[mid_out],
            [tiles.max_tiles * tg, mat.n.div_ceil(cfg.tn), 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Ceiling for [`Self::n0_expert_prefill`]: plain half / bfloat expert weights
    /// (`w`: `Elem::U8` bytes of `[E, n, k]` TW values) copied to threadgroup memory
    /// (`direct = false`) or read straight from device memory (`direct = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn n0_copy_prefill(
        &self,
        batch: &mut B::Batch,
        w: &View<B>,
        experts: u32,
        n: u32,
        k: u32,
        x_sorted: &View<B>,
        tiles: &N0Tiles<B>,
        nslots: u32,
        cfg: N0PrefillCfg,
        direct: bool,
        out_sorted: &View<B>,
    ) -> Result<()> {
        let tw = x_sorted.elem;
        tw_check(tw)?;
        // For the copy ceiling `tiny` means "no load": the threadgroup tile stays zero, which
        // measures the bare threadgroup-operand matmul2d loop (output is not meaningful).
        Self::n0_check_cfg(N0PrefillCfg { tiny: false, ..cfg }, k, tiles.tm)?;
        check_view(
            "w",
            w,
            Elem::U8,
            u64::from(experts) * u64::from(n) * u64::from(k) * 2,
        )?;
        check_view("x_sorted", x_sorted, tw, u64::from(nslots) * u64::from(k))?;
        check_view(
            "out_sorted",
            out_sorted,
            Elem::F32,
            u64::from(nslots) * u64::from(n),
        )?;
        let pipe = self.pipes.pipe(
            defs::FAM_N0_COPY_PREFILL_TG,
            None,
            defs::n0_copy_prefill_tg,
            &[
                ("TW", TemplateValue::Type(tw)),
                ("TM", TemplateValue::Int(cfg.tm as i32)),
                ("TN", TemplateValue::Int(cfg.tn as i32)),
                ("TK", TemplateValue::Int(cfg.tk as i32)),
                ("NSG", TemplateValue::Int(cfg.nsg as i32)),
                ("DIRECT", TemplateValue::Bool(direct)),
                ("DB", TemplateValue::Bool(cfg.db)),
                ("SEG", TemplateValue::Int(cfg.seg as i32)),
                ("TINY", TemplateValue::Bool(cfg.tiny)),
                ("PASSES", TemplateValue::Int(1)),
            ],
            &[
                (tw, false),
                (Elem::U8, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32],
        )?;
        let tg = cfg.nsg * 32;
        self.pipes.launch(
            batch,
            defs::FAM_N0_COPY_PREFILL_TG,
            &pipe,
            &[
                Arg::Buf(x_sorted),
                Arg::Buf(w),
                Arg::Buf(&tiles.tile_exp),
                Arg::Buf(&tiles.tile_off),
                Arg::Buf(&tiles.tile_len),
                Arg::scalar_i32(n as i32),
                Arg::scalar_i32(k as i32),
                Arg::scalar_i32(nslots as i32),
            ],
            &[out_sorted],
            [tiles.max_tiles * tg, n.div_ceil(cfg.tn), 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Weight probe: decode one native matrix `[n, k]` (codes `w`, scales `sc`, MXFP8 `rexp[n]`)
    /// through the kernels' own helpers into `dot` (F32), `th` (F16) and `tb` (BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn n0_probe(
        &self,
        batch: &mut B::Batch,
        fmt: NativeFmt,
        w: &View<B>,
        sc: &View<B>,
        rexp: &View<B>,
        n: u32,
        k: u32,
        dot: &View<B>,
        th: &View<B>,
        tb: &View<B>,
    ) -> Result<()> {
        let nk = u64::from(n) * u64::from(k);
        check_view("dot", dot, Elem::F32, nk)?;
        check_view("th", th, Elem::F16, nk)?;
        check_view("tb", tb, Elem::BF16, nk)?;
        let (fam, def_fn): (&'static str, fn() -> gpu_rt::KernelDef) = match fmt {
            NativeFmt::NvFp4 => (defs::FAM_N0_NV_PROBE, defs::n0_nv_probe),
            NativeFmt::MxFp8 => (defs::FAM_N0_MX_PROBE, defs::n0_mx_probe),
        };
        let pipe = self.pipes.pipe(
            fam,
            None,
            def_fn,
            &[],
            &[
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[Elem::F32, Elem::F16, Elem::BF16],
        )?;
        let segs = k / 32;
        self.pipes.launch(
            batch,
            fam,
            &pipe,
            &[
                Arg::Buf(w),
                Arg::Buf(sc),
                Arg::Buf(rexp),
                Arg::scalar_i32(n as i32),
                Arg::scalar_i32(k as i32),
            ],
            &[dot, th, tb],
            [segs, n, 1],
            [segs.min(64), 1, 1],
        )?;
        Ok(())
    }

    /// Dense BF16 decode/verify: `out[m, n] = Σ_k x[m, k] · W[n, k]` with FP32 sums.
    /// `x` is F16 or BF16; `w` is `Elem::U8` BF16 bits `[n, k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_bf16_decode(
        &self,
        batch: &mut B::Batch,
        w: &View<B>,
        n: u32,
        k: u32,
        x: &View<B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        if k == 0 || !k.is_multiple_of(128) {
            return Err(KernelError::NotMultipleOf128 {
                what: "k",
                value: k,
            });
        }
        tw_check(x.elem)?;
        check_view("w", w, Elem::U8, u64::from(n) * u64::from(k) * 2)?;
        check_view("x", x, x.elem, u64::from(rows) * u64::from(k))?;
        check_view("out", out, out.elem, u64::from(rows) * u64::from(n))?;
        let rows_cap = match rows {
            1 => 1,
            2 => 2,
            3..=4 => 4,
            _ => 8,
        };
        let pipe = self.pipes.pipe(
            defs::FAM_N0_BF16_DECODE_ROW,
            None,
            defs::n0_bf16_decode_row,
            &[
                ("K_DIM", TemplateValue::Int(k as i32)),
                ("ROWS", TemplateValue::Int(rows_cap as i32)),
                ("XT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (x.elem, false),
                (Elem::U8, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_N0_BF16_DECODE_ROW,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(n as i32),
            ],
            &[out],
            [n.div_ceil(16) * 128, rows.div_ceil(rows_cap), 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// Dense BF16 prefill `matmul2d(bfloat, bfloat)` with `(tm, tn, nsg)` tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_bf16_prefill(
        &self,
        batch: &mut B::Batch,
        w: &View<B>,
        n: u32,
        k: u32,
        x: &View<B>,
        rows: u32,
        tile: (u32, u32, u32),
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        check_view("w", w, Elem::U8, u64::from(n) * u64::from(k) * 2)?;
        check_view("x", x, Elem::BF16, u64::from(rows) * u64::from(k))?;
        check_view("out", out, out.elem, u64::from(rows) * u64::from(n))?;
        let (tm, tn, nsg) = tile;
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pipe = self.pipes.pipe_with_hints(
            defs::FAM_N0_BF16_PREFILL_NAX,
            None,
            defs::n0_bf16_prefill_nax,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::BF16, false),
                (Elem::U8, false),
                (Elem::I32, true),
                (Elem::I32, true),
                (Elem::I32, true),
            ],
            &[out.elem],
            hints,
        )?;
        self.pipes.launch(
            batch,
            defs::FAM_N0_BF16_PREFILL_NAX,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(n as i32),
                Arg::scalar_i32(k as i32),
            ],
            &[out],
            [n.div_ceil(tn) * tg, rows.div_ceil(tm), 1],
            [tg, 1, 1],
        )?;
        Ok(())
    }

    /// Same-run baseline: the production `T4`/`T8` M=1 routed projection kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_baseline_m1(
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
        self.moe_m1_proj(
            batch, tier, x, c, w, s, ids, topk, k_dim, n_dim, in_is_slot, out,
        )
    }

    /// Same-run baseline: the production `T4`/`T8` bucketed routed projection kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_baseline_bucket(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x: &View<B>,
        c: &View<B>,
        w: &View<B>,
        s: &View<B>,
        bk: &N0Buckets<B>,
        in_is_slot: bool,
        k_dim: u32,
        n_dim: u32,
        out: &View<B>,
    ) -> Result<()> {
        let b_in = if in_is_slot { &bk.b_slots } else { &bk.b_rows };
        self.moe_bucket_proj(
            batch,
            tier,
            x,
            c,
            w,
            s,
            &bk.b_exp,
            &bk.b_cnt,
            b_in,
            &bk.b_slots,
            bk.nslots,
            k_dim,
            n_dim,
            bk.cap,
            out,
        )
    }

    /// Same-run baseline: the production `T4`/`T8` sorted NAX prefill projection kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn n0_baseline_prefill(
        &self,
        batch: &mut B::Batch,
        tier: Tier,
        x_sorted: &View<B>,
        c_sorted: &View<B>,
        w: &View<B>,
        s: &View<B>,
        sids: &View<B>,
        tiles: &N0Tiles<B>,
        nslots: u32,
        tile: (u32, u32, u32),
        k_dim: u32,
        n_dim: u32,
        out_sorted: &View<B>,
    ) -> Result<()> {
        let (tm, tn, nsg) = tile;
        if tm != tiles.tm {
            return Err(KernelError::Shape(format!(
                "baseline tile TM {tm} != plan TM {}",
                tiles.tm
            )));
        }
        self.moe_prefill_proj(
            batch,
            tier,
            x_sorted,
            c_sorted,
            w,
            s,
            sids,
            &tiles.tile_exp,
            &tiles.tile_off,
            &tiles.tile_len,
            nslots,
            tiles.max_tiles,
            tm,
            tn,
            nsg,
            k_dim,
            n_dim,
            out_sorted,
        )
    }
}
