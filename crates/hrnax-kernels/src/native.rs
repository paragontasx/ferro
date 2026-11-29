//! Native-expert routed MoE chains for the engine (Plan N, `hrnax-n-experts` + Option A FP32):
//! the release's own NVFP4 (layers 0–19) and MXFP8 (layers 20–23) expert bytes, served as stored.
//!
//! The experts read the **unrotated** normed hidden state (the router's input) as either `F16` or
//! `F32`; there is no `rms_hfull` and no per-expert `su`. Chain per visit:
//! `gate_up` (native kernel) → [`n0_mid_softcap`](crate::defs::n0_mid_softcap) (soft-capped
//! SwiGLU, unrotated) → `down` (native kernel) → the existing fixed-order weighted reduce
//! (+ fused post-MLP short conv and residual on the decode path).
//!
//! - Decode / verify (`1..=16` rows): M=1 gathered kernel or bucketed kernel (`F16` or `F32`
//!   input and mid); 0-ULP identical per row whatever the row count (same per-row arithmetic in
//!   both kernels, Gate N0).
//! - Prefill: GPU-sorted slots, tile plan `TM = 64`, threadgroup decode + `matmul2d`
//!   (Gate N0's best tile `64×32×64`, 4 simdgroups, double buffer), half tile unless the bank
//!   needs the bfloat tile (an MXFP8 row whose block exponents span more than 15).
//!   For `F32` inputs, each `TK` weight tile is decoded once into threadgroup memory and reused
//!   across 2 `half` planes (22-bit mantissa) or 3 `bfloat` planes (exact 24-bit FP32).
//!   Non-NAX GPUs run prefill through the decode kernels in chunks of 16 rows.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::api::{DecodeBuckets, HrnaxKernels, HwClass, MoeConvSlice, check_out_type, check_view};
use crate::defs;
use crate::error::{KernelError, Result};
use crate::n0::{N0PrefillCfg, NativeExpertMat, NativeFmt, n0_max_tiles};
use crate::routed::{DECODE_BUCKET_CAP, MAX_EXPERTS, MAX_TOPK};

/// Minimum bucket row count to route hot `NVFP4` decode buckets (`rows > 16`) through NAX `matmul2d`.
pub const NAX_BUCKET_MIN_ROWS_NV: u32 = 16;

/// The prefill tile for `down` on NVFP4 (Gate N0 best: 64×32×64, 4 simdgroups, double buffer, 8 KiB).
pub const NATIVE_PREFILL_CFG: N0PrefillCfg = N0PrefillCfg {
    tm: 64,
    tn: 32,
    tk: 64,
    nsg: 4,
    db: true,
    seg: 32,
    tiny: false,
};

/// Single-buffer 64×64×64 (8 KiB smem, 4 TGs/core, 4 simdgroups) tile for register-fused
/// `gate_up` + soft-capped SwiGLU -> `mid` (NVFP4 + MXFP8) and MXFP8 `down`.
pub const NATIVE_PREFILL_64X64_CFG: N0PrefillCfg = N0PrefillCfg {
    tm: 64,
    tn: 64,
    tk: 64,
    nsg: 4,
    db: false,
    seg: 32,
    tiny: false,
};

/// Largest MXFP8 block-exponent span within a row that the half prefill tile holds exactly.
pub const MXFP8_HALF_TILE_MAX_SPAN: u8 = 15;
/// E8M0 bytes the native kernels handle exactly (Gate N0: `e ≥ 10` keeps FP32 products normal,
/// `e ≤ 246` keeps the folded scale finite).
pub const E8M0_MIN: u8 = 10;
pub const E8M0_MAX: u8 = 246;

/// One layer's native routed experts on device.
pub struct NativeExpertBank<B: Backend> {
    pub experts: u32,
    pub hidden: u32,
    pub inter: u32,
    /// `[E, 2·inter, hidden]` (rows even = gate, odd = up).
    pub gate_up: NativeExpertMat<B>,
    /// `[E, hidden, inter]`.
    pub down: NativeExpertMat<B>,
    /// Prefill tile / input type of `gate_up` (`F16` or `BF16`).
    pub gate_up_tile: Elem,
    /// Prefill tile / input type of `down` (`F16` or `BF16`).
    pub down_tile: Elem,
}

impl<B: Backend> NativeExpertBank<B> {
    pub fn fmt(&self) -> NativeFmt {
        self.gate_up.fmt
    }

    pub fn check(&self) -> Result<()> {
        self.gate_up.check()?;
        self.down.check()?;
        let ok = self.gate_up.fmt == self.down.fmt
            && self.gate_up.experts == self.experts
            && self.down.experts == self.experts
            && self.gate_up.n == 2 * self.inter
            && self.gate_up.k == self.hidden
            && self.down.n == self.hidden
            && self.down.k == self.inter
            && self.experts <= MAX_EXPERTS
            && matches!(self.gate_up_tile, Elem::F16 | Elem::BF16)
            && matches!(self.down_tile, Elem::F16 | Elem::BF16);
        if ok {
            Ok(())
        } else {
            Err(KernelError::Shape(format!(
                "native bank {}: E={} hidden={} inter={} gate_up [{}x{}] down [{}x{}] tiles {:?}/{:?}",
                self.fmt().name(),
                self.experts,
                self.hidden,
                self.inter,
                self.gate_up.n,
                self.gate_up.k,
                self.down.n,
                self.down.k,
                self.gate_up_tile,
                self.down_tile
            )))
        }
    }

    /// Device bytes of the bank (codes, block scales, NVFP4 `g`, MXFP8 `rexp`).
    pub fn device_bytes(&self) -> u64 {
        [&self.gate_up, &self.down]
            .iter()
            .map(|m| {
                m.w.bytes()
                    + m.sc.bytes()
                    + m.g.as_ref().map_or(0, |v| v.bytes())
                    + m.rexp.as_ref().map_or(0, |v| v.bytes())
            })
            .sum()
    }
}

// ------------------------------------------------------------------ host-side load helpers

/// NVFP4 per-expert global scale `g[e] = amax[e] / denom`, one IEEE f32 division each (the
/// format contract, `hrnax-v3` §1). Fails closed on a non-finite or non-positive input.
pub fn nvfp4_global_scales(amax: &[f32], denom: f32) -> Result<Vec<f32>> {
    if !denom.is_finite() || denom <= 0.0 {
        return Err(KernelError::Shape(format!(
            "NVFP4 outer scale denominator {denom} is not finite and > 0"
        )));
    }
    amax.iter()
        .enumerate()
        .map(|(e, &a)| {
            if !a.is_finite() || a <= 0.0 {
                return Err(KernelError::Shape(format!(
                    "NVFP4 amax[{e}] = {a} is not finite and > 0"
                )));
            }
            let g = a / denom;
            if !g.is_finite() || g <= 0.0 {
                return Err(KernelError::Shape(format!(
                    "NVFP4 g[{e}] = {a} / {denom} is not a normal positive f32"
                )));
            }
            Ok(g)
        })
        .collect()
}

/// Fails closed on an E4M3 NaN byte (`0x7F`, `0xFF`) among NVFP4 block scales.
pub fn nvfp4_check_scales(scales: &[u8]) -> Result<()> {
    match scales.iter().position(|&b| b & 0x7F == 0x7F) {
        Some(i) => Err(KernelError::Shape(format!(
            "NVFP4 block scale {i} is an E4M3 NaN byte {:#04x}",
            scales[i]
        ))),
        None => Ok(()),
    }
}

/// What a scan of one MXFP8 matrix's E8M0 scales finds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mxfp8Scan {
    /// Per-row largest E8M0 byte (`[rows]`), the base the half prefill tile folds out.
    pub rexp: Vec<u8>,
    /// Rows whose block exponents span more than [`MXFP8_HALF_TILE_MAX_SPAN`].
    pub wide_rows: u64,
}

impl Mxfp8Scan {
    /// The prefill tile type the matrix needs: half when every row fits, else bfloat.
    pub fn tile(&self) -> Elem {
        if self.wide_rows == 0 {
            Elem::F16
        } else {
            Elem::BF16
        }
    }
}

/// Scans `[rows, k / 32]` E8M0 bytes: per-row max, span > 15 count, and the kernels' safe range
/// (fails closed outside `10..=246`).
pub fn mxfp8_scan_scales(scales: &[u8], rows: u64, k: u32) -> Result<Mxfp8Scan> {
    let nb = (k / 32) as usize;
    if k == 0 || !k.is_multiple_of(32) || scales.len() as u64 != rows * nb as u64 {
        return Err(KernelError::Shape(format!(
            "MXFP8 scales: {} bytes for {rows} rows of k={k}",
            scales.len()
        )));
    }
    let mut rexp = Vec::with_capacity(rows as usize);
    let mut wide_rows = 0u64;
    for (r, row) in scales.chunks_exact(nb).enumerate() {
        let (mut lo, mut hi) = (u8::MAX, 0u8);
        for &e in row {
            lo = lo.min(e);
            hi = hi.max(e);
        }
        if lo < E8M0_MIN || hi > E8M0_MAX {
            return Err(KernelError::Shape(format!(
                "MXFP8 row {r}: E8M0 bytes {lo}..={hi} outside the kernels' range {E8M0_MIN}..={E8M0_MAX}"
            )));
        }
        if hi - lo > MXFP8_HALF_TILE_MAX_SPAN {
            wide_rows += 1;
        }
        rexp.push(hi);
    }
    Ok(Mxfp8Scan { rexp, wide_rows })
}

// ------------------------------------------------------------------ chains

/// Number of `tile`-typed activation planes needed for `x_elem` in native-expert NAX prefill:
/// - `F16` → 1 plane (`half` exact copy, or `bfloat` round for wide-span MXFP8).
/// - `F32` + `F16` tile → 2 `half` planes (22-bit precision, rel ≤ 2^-22).
/// - `F32` + `BF16` tile → 3 `bfloat` planes (exact 24-bit FP32).
pub fn native_prefill_planes(x_elem: Elem, tile: Elem) -> Result<u32> {
    match (x_elem, tile) {
        (Elem::F16, Elem::F16 | Elem::BF16) => Ok(1),
        (Elem::F32, Elem::F16) => Ok(2),
        (Elem::F32, Elem::BF16) => Ok(3),
        (Elem::F16 | Elem::F32, t) => Err(KernelError::BadOutputType(t)),
        (x, _) => Err(KernelError::BadInputType(x)),
    }
}

fn check_meta(topk: u32, rows: u32) -> Result<()> {
    if rows == 0 {
        return Err(KernelError::NoRows);
    }
    if topk == 0 || topk > MAX_TOPK {
        return Err(KernelError::BadTopk(topk));
    }
    Ok(())
}

impl<B: Backend> HrnaxKernels<B> {
    /// Soft-capped SwiGLU mid, unrotated: `gu` F32 `[slots, 2·inter]` → `mid` (F16 / BF16 / F32)
    /// `[slots, inter]`.
    #[allow(clippy::too_many_arguments)]
    pub fn native_mid(
        &self,
        batch: &mut B::Batch,
        gu: &View<B>,
        slots: u32,
        inter: u32,
        gate_cap: f32,
        up_cap: f32,
        mid: &View<B>,
    ) -> Result<()> {
        self.native_mid_planes(batch, gu, slots, inter, gate_cap, up_cap, 1, mid)
    }

    /// Multi-plane soft-capped SwiGLU mid, unrotated: `gu` F32 `[slots, 2·inter]` →
    /// `mid` (F16 / BF16 / F32) `[passes, slots, inter]`. `F32` requires `passes == 1`;
    /// `F16` / `BF16` accept `passes` in `1..=3` (residual plane split in one pass).
    #[allow(clippy::too_many_arguments)]
    pub fn native_mid_planes(
        &self,
        batch: &mut B::Batch,
        gu: &View<B>,
        slots: u32,
        inter: u32,
        gate_cap: f32,
        up_cap: f32,
        passes: u32,
        mid: &View<B>,
    ) -> Result<()> {
        if inter == 0 || !inter.is_multiple_of(4) {
            return Err(KernelError::Shape(format!("native mid inter={inter}")));
        }
        let s = u64::from(slots);
        check_view("gu", gu, Elem::F32, s * 2 * u64::from(inter))?;
        if !matches!(mid.elem, Elem::F16 | Elem::BF16 | Elem::F32) {
            return Err(KernelError::BadOutputType(mid.elem));
        }
        let valid_passes = if mid.elem == Elem::F32 {
            passes == 1
        } else {
            matches!(passes, 1..=3)
        };
        if !valid_passes {
            return Err(KernelError::Shape(format!(
                "native mid passes={passes} invalid for {:?}",
                mid.elem
            )));
        }
        check_view(
            "mid",
            mid,
            mid.elem,
            u64::from(passes) * s * u64::from(inter),
        )?;
        let pipe = self.pipes.pipe(
            defs::FAM_N0_MID_SOFTCAP,
            None,
            defs::n0_mid_softcap,
            &[
                ("OutT", TemplateValue::Type(mid.elem)),
                ("PASSES", TemplateValue::Int(passes as i32)),
            ],
            &[
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[mid.elem],
        )?;
        let i4 = inter / 4;
        self.pipes.launch(
            batch,
            defs::FAM_N0_MID_SOFTCAP,
            &pipe,
            &[
                Arg::Buf(gu),
                Arg::scalar_u32(inter),
                Arg::scalar_u32(slots),
                Arg::scalar_f32(gate_cap),
                Arg::scalar_f32(up_cap),
            ],
            &[mid],
            [i4, slots, 1],
            [i4.min(256), 1, 1],
        )?;
        Ok(())
    }

    /// Gather `x [rows, k]` (`F16` or `F32`) into sorted slot order as `x_sorted.elem` (`F16` / `BF16`).
    #[allow(clippy::too_many_arguments)]
    pub fn native_gather(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        ord: &View<B>,
        k: u32,
        topk: u32,
        nslots: u32,
        x_sorted: &View<B>,
    ) -> Result<()> {
        self.native_gather_planes(batch, x, ord, k, topk, nslots, 1, x_sorted)
    }

    /// Gather `x [rows, k]` (`F16` or `F32`) into sorted slot order and split into `passes` (`1..=3`)
    /// `x_sorted.elem` (`F16` / `BF16`) planes `[passes, nslots, k]` in one fused pass.
    #[allow(clippy::too_many_arguments)]
    pub fn native_gather_planes(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        ord: &View<B>,
        k: u32,
        topk: u32,
        nslots: u32,
        passes: u32,
        x_sorted: &View<B>,
    ) -> Result<()> {
        if k == 0 || !k.is_multiple_of(4) || !x.len.is_multiple_of(u64::from(k)) {
            return Err(KernelError::Shape(format!(
                "native gather k={k} x={}",
                x.len
            )));
        }
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        check_view("x", x, x.elem, x.len)?;
        check_view("ord", ord, Elem::I32, u64::from(nslots))?;
        if !matches!(x_sorted.elem, Elem::F16 | Elem::BF16) {
            return Err(KernelError::BadOutputType(x_sorted.elem));
        }
        if !matches!(passes, 1..=3) {
            return Err(KernelError::Shape(format!(
                "native gather passes={passes} not in 1..=3"
            )));
        }
        check_view(
            "x_sorted",
            x_sorted,
            x_sorted.elem,
            u64::from(passes) * u64::from(nslots) * u64::from(k),
        )?;
        let pipe = self.pipes.pipe(
            defs::FAM_N0_GATHER_X,
            None,
            defs::n0_gather_x,
            &[
                ("XT", TemplateValue::Type(x.elem)),
                ("OutT", TemplateValue::Type(x_sorted.elem)),
                ("PASSES", TemplateValue::Int(passes as i32)),
            ],
            &[
                (x.elem, false),
                (Elem::I32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[x_sorted.elem],
        )?;
        let k4 = k / 4;
        self.pipes.launch(
            batch,
            defs::FAM_N0_GATHER_X,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(ord),
                Arg::scalar_u32(k),
                Arg::scalar_u32(topk),
                Arg::scalar_u32(nslots),
            ],
            &[x_sorted],
            [k4, nslots, 1],
            [k4.min(256), 1, 1],
        )?;
        Ok(())
    }

    /// `gate_up → mid → down` for `1..=64` decode rows (`F16` or `F32` input and mid) into `dn`
    /// F32 `[rows·topk, hidden]` (slot order). `buckets` (router-planned, `2 <= rows <= 16`) skips
    /// the planner launch.
    #[allow(clippy::too_many_arguments)]
    fn native_decode_slots(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
        rows: u32,
        ids: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        buckets: Option<&DecodeBuckets<'_, B>>,
        dn: &View<B>,
    ) -> Result<()> {
        let nax_min_cnt = if rows > 16 && self.class == HwClass::Nax {
            match bank.fmt() {
                NativeFmt::NvFp4 if rows > 32 || x.elem == Elem::F32 => NAX_BUCKET_MIN_ROWS_NV,
                NativeFmt::MxFp8 if rows > 48 && x.elem == Elem::F32 => NAX_BUCKET_MIN_ROWS_NV,
                _ => 0,
            }
        } else {
            0
        };
        self.native_decode_slots_with_min(
            batch,
            bank,
            x,
            rows,
            ids,
            topk,
            gate_cap,
            up_cap,
            buckets,
            nax_min_cnt,
            dn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn native_decode_slots_with_min(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
        rows: u32,
        ids: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        buckets: Option<&DecodeBuckets<'_, B>>,
        nax_min_cnt: u32,
        dn: &View<B>,
    ) -> Result<()> {
        if rows > DECODE_BUCKET_CAP {
            return Err(KernelError::Shape(format!(
                "native decode rows={rows} not in 1..={DECODE_BUCKET_CAP}"
            )));
        }
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        let h = u64::from(bank.hidden);
        let inter = u64::from(bank.inter);
        check_view("x", x, x.elem, u64::from(rows) * h)?;
        check_view("ids", ids, Elem::U32, ns)?;
        check_view("dn", dn, Elem::F32, ns * h)?;
        let gu = self.scratch(batch, Elem::F32, ns * 2 * inter)?;
        let mid = self.scratch(batch, x.elem, ns * inter)?;
        if rows == 1 {
            self.n0_expert_m1(batch, &bank.gate_up, x, ids, topk, false, false, &gu)?;
            self.native_mid(batch, &gu, nslots, bank.inter, gate_cap, up_cap, &mid)?;
            self.n0_expert_m1(batch, &bank.down, &mid, ids, topk, true, false, dn)?;
            return Ok(());
        }
        let planned;
        let (b_exp, b_cnt, b_rows, b_slots, cap) = match buckets {
            Some(bk) => (bk.b_exp, bk.b_cnt, bk.b_rows, bk.b_slots, bk.max_cnt),
            None => {
                let cap = rows.next_power_of_two().clamp(2, DECODE_BUCKET_CAP);
                planned = self.n0_bucket_plan(batch, ids, rows, topk, bank.experts, cap)?;
                (
                    &planned.b_exp,
                    &planned.b_cnt,
                    &planned.b_rows,
                    &planned.b_slots,
                    cap,
                )
            }
        };
        let hot = if nax_min_cnt > 0 && self.class == HwClass::Nax {
            Some(self.moe_hot_plan(batch, b_cnt, nslots, nax_min_cnt)?)
        } else {
            None
        };
        if let Some((ref hot_bi, ref hot_off, ref hot_cnt, max_hot)) = hot {
            let gu_passes = native_prefill_planes(x.elem, bank.gate_up_tile)?;
            let dn_passes = native_prefill_planes(x.elem, bank.down_tile)?;
            let cfg_gu = NATIVE_PREFILL_64X64_CFG;
            let cfg_dn = match bank.fmt() {
                NativeFmt::NvFp4 => NATIVE_PREFILL_CFG,
                NativeFmt::MxFp8 => NATIVE_PREFILL_64X64_CFG,
            };
            let (x_hot_gu, _) = self.moe_hot_gather(
                batch,
                x,
                None,
                b_rows,
                hot_bi,
                hot_off,
                hot_cnt,
                cap,
                bank.hidden,
                nslots,
                max_hot,
                gu_passes,
                bank.gate_up_tile,
            )?;
            self.n0_bucket_launch_lim(
                batch,
                &bank.gate_up,
                x,
                [b_exp, b_cnt, b_rows, b_slots],
                nslots,
                cap,
                false,
                nax_min_cnt,
                &gu,
            )?;
            self.n0_bucket_nax_launch(
                batch,
                &bank.gate_up,
                &x_hot_gu,
                b_exp,
                b_slots,
                hot_bi,
                hot_off,
                hot_cnt,
                cap,
                max_hot,
                nslots,
                gu_passes,
                cfg_gu,
                &gu,
            )?;

            self.native_mid(batch, &gu, nslots, bank.inter, gate_cap, up_cap, &mid)?;

            let (x_hot_dn, _) = self.moe_hot_gather(
                batch,
                &mid,
                None,
                b_slots,
                hot_bi,
                hot_off,
                hot_cnt,
                cap,
                bank.inter,
                nslots,
                max_hot,
                dn_passes,
                bank.down_tile,
            )?;
            self.n0_bucket_launch_lim(
                batch,
                &bank.down,
                &mid,
                [b_exp, b_cnt, b_slots, b_slots],
                nslots,
                cap,
                false,
                nax_min_cnt,
                dn,
            )?;
            self.n0_bucket_nax_launch(
                batch, &bank.down, &x_hot_dn, b_exp, b_slots, hot_bi, hot_off, hot_cnt, cap,
                max_hot, nslots, dn_passes, cfg_dn, dn,
            )
        } else {
            self.n0_bucket_launch_lim(
                batch,
                &bank.gate_up,
                x,
                [b_exp, b_cnt, b_rows, b_slots],
                nslots,
                cap,
                false,
                0,
                &gu,
            )?;
            self.native_mid(batch, &gu, nslots, bank.inter, gate_cap, up_cap, &mid)?;
            self.n0_bucket_launch_lim(
                batch,
                &bank.down,
                &mid,
                [b_exp, b_cnt, b_slots, b_slots],
                nslots,
                cap,
                false,
                0,
                dn,
            )
        }
    }

    /// Fused native decode / verify routed MoE (`1..=64` rows) + static post-MLP short conv +
    /// residual per slice (the `hrnax_moe_reduce_conv_resid` kernel the HR-NAX path uses).
    /// Strictly 0-ULP identical per row across row counts, tree verify and multi-slot batches.
    #[allow(clippy::too_many_arguments)]
    pub fn native_decode_fused_conv(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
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
        check_meta(topk, rows)?;
        let ns = u64::from(rows * topk);
        let h = u64::from(bank.hidden);
        check_view("weights", weights, Elem::F32, ns)?;
        let dn = self.scratch(batch, Elem::F32, ns * h)?;
        self.native_decode_slots(
            batch, bank, x, rows, ids, topk, gate_cap, up_cap, buckets, &dn,
        )?;
        let tk = u64::from(topk);
        for sl in slices {
            let ro = u64::from(sl.row_off);
            let s_slots = u64::from(sl.rows) * tk;
            let dn_s = dn.slice(ro * tk * h, s_slots * h);
            let w_s = weights.slice(ro * tk, s_slots);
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
                bank.hidden,
                topk,
                sl.conv_k,
                sl.conv_div,
                sl.out,
            )?;
        }
        Ok(())
    }

    /// Native decode routed MoE for any row count (chunks of 16) into `out [rows, hidden]`
    /// (F32 / BF16 / F16) with the fixed-order weighted reduce: the unfused path (tracing, tests).
    #[allow(clippy::too_many_arguments)]
    pub fn native_routed_decode(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        out: &View<B>,
    ) -> Result<()> {
        bank.check()?;
        check_meta(topk, rows)?;
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        let h = u64::from(bank.hidden);
        let tk = u64::from(topk);
        check_view("x", x, x.elem, u64::from(rows) * h)?;
        check_view("ids", ids, Elem::U32, u64::from(rows) * tk)?;
        check_view("weights", weights, Elem::F32, u64::from(rows) * tk)?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * h)?;
        let mut r0 = 0u32;
        while r0 < rows {
            let chunk = (rows - r0).min(DECODE_BUCKET_CAP);
            let ns = u64::from(chunk) * tk;
            let r = u64::from(r0);
            let dn = self.scratch(batch, Elem::F32, ns * h)?;
            self.native_decode_slots(
                batch,
                bank,
                &x.slice(r * h, u64::from(chunk) * h),
                chunk,
                &ids.slice(r * tk, ns),
                topk,
                gate_cap,
                up_cap,
                None,
                &dn,
            )?;
            self.native_reduce(
                batch,
                &dn,
                &weights.slice(r * tk, ns),
                chunk,
                bank.hidden,
                topk,
                &out.slice(r * h, u64::from(chunk) * h),
            )?;
            r0 += chunk;
        }
        Ok(())
    }

    /// Fixed-order weighted reduce `out[row] = Σ_k w[row,k] · dn[row·topk + k]` (`hrnax_moe_reduce`).
    #[allow(clippy::too_many_arguments)]
    fn native_reduce(
        &self,
        batch: &mut B::Batch,
        dn: &View<B>,
        weights: &View<B>,
        rows: u32,
        hidden: u32,
        topk: u32,
        out: &View<B>,
    ) -> Result<()> {
        let pipe = self.pipes.pipe(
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
        let h4 = hidden / 4;
        self.pipes.launch(
            batch,
            defs::FAM_MOE_REDUCE,
            &pipe,
            &[
                Arg::Buf(dn),
                Arg::Buf(weights),
                Arg::scalar_u32(hidden),
                Arg::scalar_u32(topk),
            ],
            &[out],
            [h4, rows, 1],
            [h4.min(256), 1, 1],
        )?;
        Ok(())
    }

    /// Native sorted prefill on GPU-sorted `(sids, ord)` (`ops::sort_slots`) into
    /// `out [rows, hidden]` (F32 / BF16 / F16). Non-NAX GPUs: decode kernels, 16 rows a chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn native_prefill_sorted(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        sids: &View<B>,
        ord: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        bank.check()?;
        check_meta(topk, rows)?;
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        if self.class != HwClass::Nax {
            return self.native_routed_decode(
                batch, bank, x, rows, ids, weights, topk, gate_cap, up_cap, out,
            );
        }
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        let h = u64::from(bank.hidden);
        let _inter = u64::from(bank.inter);
        check_view("x", x, x.elem, u64::from(rows) * h)?;
        check_view("weights", weights, Elem::F32, ns)?;
        check_view("sids", sids, Elem::U32, ns)?;
        check_view("ord", ord, Elem::I32, ns)?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * h)?;
        if bank.fmt() == NativeFmt::MxFp8
            && (bank.gate_up.rexp.is_none() || bank.down.rexp.is_none())
        {
            return Err(KernelError::Shape("MXFP8 prefill needs rexp".into()));
        }
        let gu_cfg = NATIVE_PREFILL_64X64_CFG;
        let dn_cfg = match bank.fmt() {
            NativeFmt::NvFp4 => NATIVE_PREFILL_CFG,
            NativeFmt::MxFp8 => NATIVE_PREFILL_64X64_CFG,
        };
        self.native_prefill_sorted_with_cfg(
            batch, bank, x, rows, ids, weights, topk, gate_cap, up_cap, sids, ord, gu_cfg, dn_cfg,
            out,
        )
    }

    /// Native sorted prefill with explicit `(gu_cfg, dn_cfg)` tile configs (`gu_cfg.tm == dn_cfg.tm`).
    #[allow(clippy::too_many_arguments)]
    pub fn native_prefill_sorted_with_cfg(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        sids: &View<B>,
        ord: &View<B>,
        gu_cfg: N0PrefillCfg,
        dn_cfg: N0PrefillCfg,
        out: &View<B>,
    ) -> Result<()> {
        bank.check()?;
        check_meta(topk, rows)?;
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        if self.class != HwClass::Nax {
            return self.native_routed_decode(
                batch, bank, x, rows, ids, weights, topk, gate_cap, up_cap, out,
            );
        }
        let nslots = rows * topk;
        let ns = u64::from(nslots);
        let h = u64::from(bank.hidden);
        let inter = u64::from(bank.inter);
        check_view("x", x, x.elem, u64::from(rows) * h)?;
        check_view("weights", weights, Elem::F32, ns)?;
        check_view("sids", sids, Elem::U32, ns)?;
        check_view("ord", ord, Elem::I32, ns)?;
        check_out_type(out.elem)?;
        check_view("out", out, out.elem, u64::from(rows) * h)?;
        if bank.fmt() == NativeFmt::MxFp8
            && (bank.gate_up.rexp.is_none() || bank.down.rexp.is_none())
        {
            return Err(KernelError::Shape("MXFP8 prefill needs rexp".into()));
        }
        let tiles = self.n0_tile_plan(batch, sids, ord, nslots, bank.experts, gu_cfg.tm)?;
        debug_assert_eq!(
            tiles.max_tiles,
            n0_max_tiles(nslots, bank.experts, gu_cfg.tm)
        );

        let gu_passes = native_prefill_planes(x.elem, bank.gate_up_tile)?;
        let dn_passes = native_prefill_planes(x.elem, bank.down_tile)?;
        let x_sorted = self.scratch(batch, bank.gate_up_tile, u64::from(gu_passes) * ns * h)?;
        self.native_gather_planes(
            batch,
            x,
            ord,
            bank.hidden,
            topk,
            nslots,
            gu_passes,
            &x_sorted,
        )?;
        let mid = self.scratch(batch, bank.down_tile, u64::from(dn_passes) * ns * inter)?;
        self.n0_expert_prefill_gumid(
            batch,
            &bank.gate_up,
            &x_sorted,
            &tiles,
            nslots,
            gu_passes,
            dn_passes,
            gate_cap,
            up_cap,
            gu_cfg,
            &mid,
        )?;
        let dn = self.scratch(batch, Elem::F32, ns * h)?;
        self.n0_expert_prefill_planes(
            batch, &bank.down, &mid, &tiles, nslots, dn_passes, dn_cfg, &dn,
        )?;

        let pipe = self.pipes.pipe(
            defs::FAM_MOE_SCATTER_REDUCE,
            None,
            defs::moe_scatter_reduce,
            &[("OutT", TemplateValue::Type(out.elem))],
            &[
                (Elem::F32, false),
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
            &pipe,
            &[
                Arg::Buf(&dn),
                Arg::Buf(&tiles.inv_ord),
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

    /// Hybrid bucketed SIMD (`cnt < nax_min_cnt`) + hot-bucket NAX (`cnt >= nax_min_cnt`) native MoE decode.
    #[allow(clippy::too_many_arguments)]
    pub fn native_decode_hybrid(
        &self,
        batch: &mut B::Batch,
        bank: &NativeExpertBank<B>,
        x: &View<B>,
        rows: u32,
        ids: &View<B>,
        weights: &View<B>,
        topk: u32,
        gate_cap: f32,
        up_cap: f32,
        nax_min_cnt: u32,
        out: &View<B>,
    ) -> Result<()> {
        bank.check()?;
        check_meta(topk, rows)?;
        if !matches!(x.elem, Elem::F16 | Elem::F32) {
            return Err(KernelError::BadInputType(x.elem));
        }
        check_view("weights", weights, Elem::F32, u64::from(rows * topk))?;
        check_out_type(out.elem)?;
        check_view(
            "out",
            out,
            out.elem,
            u64::from(rows) * u64::from(bank.hidden),
        )?;
        if rows <= 1 || rows > DECODE_BUCKET_CAP || self.class != HwClass::Nax || nax_min_cnt == 0 {
            return self.native_routed_decode(
                batch, bank, x, rows, ids, weights, topk, gate_cap, up_cap, out,
            );
        }
        let ns = u64::from(rows * topk);
        let h = u64::from(bank.hidden);
        let dn = self.scratch(batch, Elem::F32, ns * h)?;
        self.native_decode_slots_with_min(
            batch,
            bank,
            x,
            rows,
            ids,
            topk,
            gate_cap,
            up_cap,
            None,
            nax_min_cnt,
            &dn,
        )?;
        self.native_reduce(batch, &dn, weights, rows, bank.hidden, topk, out)
    }
}
