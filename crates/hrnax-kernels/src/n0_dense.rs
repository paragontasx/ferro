//! Exact dense BF16 linears for attention (Plan N, `hrnax-n-dense`): the release's BF16 `[N, K]`
//! weights, unrotated, no scales.
//!
//! - Decode/verify: [`HrnaxKernels::bf16_project`] (one projection) and
//!   [`HrnaxKernels::bf16_project_multi`] (2..=5 projections with their own inputs in one dispatch),
//!   both on the same tile code, so outputs are 0-ULP identical to each other and across `M`.
//! - Prefill: [`HrnaxKernels::n0_bf16_prefill`] (`matmul2d(bfloat, bfloat)`, Gate N0).
//!
//! Decode activations are F32, F16 or BF16 (`x.elem`); FP32 products and sums. Prefill runs
//! `matmul2d(bfloat, bfloat)` over 1, 2 or 3 exact bfloat planes of the activations
//! ([`HrnaxKernels::bf16_prefill_planes`]): 1 plane = BF16-rounded input, 2 = the F16 input exactly,
//! 3 = the FP32 input exactly (barring BF16 underflow of the last plane).

use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipelineHints, TemplateValue, View};

use crate::api::{HrnaxKernels, HwClass, check_view};
use crate::error::{KernelError, Result};

const TILE: &str = include_str!("../msl/n0_bf16_tile.metal");

pub const FAM_N0D_ROW: &str = "hrnax_n0d_bf16_row";
pub const FAM_N0D_MULTI: &str = "hrnax_n0d_bf16_multi";
pub const FAM_N0D_SPLIT: &str = "hrnax_n0d_bf16_split";
pub const FAM_N0D_PREFILL_SPLIT: &str = "hrnax_n0d_bf16_prefill_split";
pub const FAM_N0D_HALF_SPLIT: &str = "hrnax_n0d_half_split";
pub const FAM_N0D_PREFILL_HALF: &str = "hrnax_n0d_bf16_prefill_half";

const MPP: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";

fn def_split() -> KernelDef {
    KernelDef {
        name: FAM_N0D_SPLIT,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/n0_bf16_split.metal").into(),
        inputs: vec!["x", "len"],
        outputs: vec!["planes"],
    }
}

fn def_prefill_split() -> KernelDef {
    KernelDef {
        name: FAM_N0D_PREFILL_SPLIT,
        lang: Lang::Msl,
        header: MPP.into(),
        body: include_str!("../msl/n0_bf16_prefill_split.metal").into(),
        inputs: vec!["planes", "w", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn def_half_split() -> KernelDef {
    KernelDef {
        name: FAM_N0D_HALF_SPLIT,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/n0_half_split.metal").into(),
        inputs: vec!["x", "len"],
        outputs: vec!["planes"],
    }
}

fn def_prefill_half() -> KernelDef {
    KernelDef {
        name: FAM_N0D_PREFILL_HALF,
        lang: Lang::Msl,
        header: MPP.into(),
        body: include_str!("../msl/n0_bf16_prefill_half.metal").into(),
        inputs: vec!["planes", "w", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn def_row() -> KernelDef {
    KernelDef {
        name: FAM_N0D_ROW,
        lang: Lang::Msl,
        header: TILE.into(),
        body: include_str!("../msl/n0_bf16_row.metal").into(),
        inputs: vec!["x", "w", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

fn def_multi(count: usize) -> KernelDef {
    const XS: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
    const WS: [&str; 8] = ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"];
    const OS: [&str; 8] = [
        "out0", "out1", "out2", "out3", "out4", "out5", "out6", "out7",
    ];
    let mut inputs = Vec::with_capacity(2 * count + 1);
    for i in 0..count {
        inputs.push(XS[i]);
        inputs.push(WS[i]);
    }
    inputs.push("m_dim");
    KernelDef {
        name: FAM_N0D_MULTI,
        lang: Lang::Msl,
        header: format!("#define N0D_COUNT {count}\n{TILE}"),
        body: include_str!("../msl/n0_bf16_multi.metal").into(),
        inputs,
        outputs: OS[..count].to_vec(),
    }
}

/// One dense BF16 linear on device: `w` holds BF16 bits `[out_features, in_features]` as `Elem::U8`.
pub struct Bf16DenseLinear<B: Backend> {
    pub w: View<B>,
    pub in_features: u32,
    pub out_features: u32,
}

impl<B: Backend> Bf16DenseLinear<B> {
    pub fn check(&self) -> Result<()> {
        if self.in_features == 0 || !self.in_features.is_multiple_of(128) {
            return Err(KernelError::NotMultipleOf128 {
                what: "in_features",
                value: self.in_features,
            });
        }
        if self.out_features == 0 {
            return Err(KernelError::Shape("out_features must be > 0".into()));
        }
        check_view(
            "w",
            &self.w,
            Elem::U8,
            u64::from(self.out_features) * u64::from(self.in_features) * 2,
        )
    }

    /// Weight bytes read per pass.
    pub fn bytes(&self) -> u64 {
        u64::from(self.out_features) * u64::from(self.in_features) * 2
    }
}

/// One projection of [`HrnaxKernels::bf16_project_multi`].
pub struct Bf16Proj<'a, B: Backend> {
    pub lin: &'a Bf16DenseLinear<B>,
    /// `[rows, in_features]`, F16 or BF16 (same type for every projection of one call).
    pub x: &'a View<B>,
    /// `[rows, out_features]` (same type for every projection of one call).
    pub out: &'a View<B>,
}

fn rows_cap(rows: u32) -> u32 {
    match rows {
        1 => 1,
        2 => 2,
        3..=4 => 4,
        _ => 8,
    }
}

fn check_act(x: &View<impl Backend>) -> Result<()> {
    match x.elem {
        Elem::F32 | Elem::F16 | Elem::BF16 => Ok(()),
        e => Err(KernelError::BadInputType(e)),
    }
}

impl<B: Backend> HrnaxKernels<B> {
    /// Dense BF16 decode/verify: `out[m, n] = Σ_k x[m, k] · W[n, k]` (FP32 sums), any `rows`.
    pub fn bf16_project(
        &self,
        batch: &mut B::Batch,
        lin: &Bf16DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        lin.check()?;
        check_act(x)?;
        let (k, n) = (lin.in_features, lin.out_features);
        check_view("x", x, x.elem, u64::from(rows) * u64::from(k))?;
        if !out.elem.is_float() {
            return Err(KernelError::BadOutputType(out.elem));
        }
        check_view("out", out, out.elem, u64::from(rows) * u64::from(n))?;
        if self.class == HwClass::Nax && rows > 16 {
            return match x.elem {
                Elem::F32 => self.bf16_prefill_half_planes(batch, lin, x, rows, 2, out),
                Elem::F16 => self.bf16_prefill_half_planes(batch, lin, x, rows, 1, out),
                Elem::BF16 => self.bf16_prefill(batch, lin, x, rows, out),
                e => Err(KernelError::BadInputType(e)),
            };
        }
        let rc = rows_cap(rows);
        let pipe = self.pipes.pipe(
            FAM_N0D_ROW,
            None,
            def_row,
            &[
                ("K_DIM", TemplateValue::Int(k as i32)),
                ("ROWS", TemplateValue::Int(rc as i32)),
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
            FAM_N0D_ROW,
            &pipe,
            &[
                Arg::Buf(x),
                Arg::Buf(&lin.w),
                Arg::scalar_i32(rows as i32),
                Arg::scalar_i32(n as i32),
            ],
            &[out],
            [n.div_ceil(16) * 128, rows.div_ceil(rc), 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// 2..=8 dense BF16 projections sharing `in_features`, the activation type and the output
    /// type, each with its own input, in one dispatch; 0-ULP identical to one
    /// [`Self::bf16_project`] per projection. Other counts or mixed shapes fall back to that.
    pub fn bf16_project_multi(
        &self,
        batch: &mut B::Batch,
        projs: &[Bf16Proj<'_, B>],
        rows: u32,
    ) -> Result<()> {
        if projs.is_empty() {
            return Ok(());
        }
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        if self.class == HwClass::Nax && rows > 16 {
            type ViewKey = (usize, u64, Elem, u64);
            let mut split_cache: Vec<(Option<ViewKey>, u32, View<B>)> = Vec::new();
            let mut x_assign: Vec<Option<usize>> = Vec::with_capacity(projs.len());
            for p in projs {
                p.lin.check()?;
                check_act(p.x)?;
                check_view(
                    "x",
                    p.x,
                    p.x.elem,
                    u64::from(rows) * u64::from(p.lin.in_features),
                )?;
                if !p.out.elem.is_float() {
                    return Err(KernelError::BadOutputType(p.out.elem));
                }
                check_view(
                    "out",
                    p.out,
                    p.out.elem,
                    u64::from(rows) * u64::from(p.lin.out_features),
                )?;
                match p.x.elem {
                    Elem::F32 | Elem::F16 => {
                        let key = self
                            .b
                            .host_ptr(&p.x.buf)
                            .map(|ptr| (ptr.addr().get(), p.x.offset, p.x.elem, p.x.len));
                        if let Some(idx) = key.and_then(|k| {
                            split_cache
                                .iter()
                                .position(|(cached, _, _)| *cached == Some(k))
                        }) {
                            x_assign.push(Some(idx));
                        } else {
                            let passes = if p.x.elem == Elem::F32 { 2 } else { 1 };
                            let planes =
                                self.bf16_split_half_planes(batch, p.x, p.x.len, passes)?;
                            split_cache.push((key, passes, planes));
                            x_assign.push(Some(split_cache.len() - 1));
                        }
                    }
                    Elem::BF16 => x_assign.push(None),
                    e => return Err(KernelError::BadInputType(e)),
                }
            }
            for (p, slot) in projs.iter().zip(x_assign) {
                match slot {
                    Some(idx) => {
                        let (_, passes, ref planes) = split_cache[idx];
                        self.bf16_prefill_half_planes_presplit(
                            batch, p.lin, planes, rows, passes, p.out,
                        )?;
                    }
                    None => {
                        self.bf16_prefill(batch, p.lin, p.x, rows, p.out)?;
                    }
                }
            }
            return Ok(());
        }
        let (k, xe) = (projs[0].lin.in_features, projs[0].x.elem);
        let fusable = (2..=8).contains(&projs.len())
            && projs
                .iter()
                .all(|p| p.lin.in_features == k && p.x.elem == xe);
        if !fusable {
            for p in projs {
                self.bf16_project(batch, p.lin, p.x, rows, p.out)?;
            }
            return Ok(());
        }
        check_act(projs[0].x)?;
        for p in projs {
            p.lin.check()?;
            if !p.out.elem.is_float() {
                return Err(KernelError::BadOutputType(p.out.elem));
            }
            check_view("x", p.x, xe, u64::from(rows) * u64::from(k))?;
            check_view(
                "out",
                p.out,
                p.out.elem,
                u64::from(rows) * u64::from(p.lin.out_features),
            )?;
        }
        const NS: [&str; 8] = ["N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7"];
        const OUT_TS: [&str; 8] = [
            "OutT0", "OutT1", "OutT2", "OutT3", "OutT4", "OutT5", "OutT6", "OutT7",
        ];
        const TAGS: [&str; 7] = ["c2", "c3", "c4", "c5", "c6", "c7", "c8"];
        let count = projs.len();
        let rc = rows_cap(rows);
        let mut templates = vec![
            ("K_DIM", TemplateValue::Int(k as i32)),
            ("ROWS", TemplateValue::Int(rc as i32)),
            ("XT", TemplateValue::Type(xe)),
        ];
        let mut ins = Vec::with_capacity(2 * count + 1);
        let mut args = Vec::with_capacity(2 * count + 1);
        let mut outs = Vec::with_capacity(count);
        let mut out_elems = Vec::with_capacity(count);
        let mut tiles = 0u32;
        for (i, p) in projs.iter().enumerate() {
            templates.push((NS[i], TemplateValue::Int(p.lin.out_features as i32)));
            templates.push((OUT_TS[i], TemplateValue::Type(p.out.elem)));
            ins.push((xe, false));
            ins.push((Elem::U8, false));
            args.push(Arg::Buf(p.x));
            args.push(Arg::Buf(&p.lin.w));
            outs.push(p.out);
            out_elems.push(p.out.elem);
            tiles += p.lin.out_features.div_ceil(16);
        }
        ins.push((Elem::I32, true));
        args.push(Arg::scalar_i32(rows as i32));
        let pipe = self.pipes.pipe(
            FAM_N0D_MULTI,
            Some(TAGS[count - 2]),
            || def_multi(count),
            &templates,
            &ins,
            &out_elems,
        )?;
        self.pipes.launch(
            batch,
            FAM_N0D_MULTI,
            &pipe,
            &args,
            &outs,
            [tiles * 128, rows.div_ceil(rc), 1],
            [128, 1, 1],
        )?;
        Ok(())
    }

    /// Dense BF16 prefill over `passes` (1..=3) exact bfloat planes of `x` (F32, F16 or BF16):
    /// split, then one `matmul2d(bfloat, bfloat)` per plane into one FP32 accumulator. `passes = 1`
    /// with a BF16 `x` is [`Self::bf16_prefill`].
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_prefill_planes(
        &self,
        batch: &mut B::Batch,
        lin: &Bf16DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        passes: u32,
        out: &View<B>,
    ) -> Result<()> {
        if !(1..=3).contains(&passes) {
            return Err(KernelError::Shape(format!(
                "prefill passes {passes} (want 1..=3)"
            )));
        }
        if passes == 1 && x.elem == Elem::BF16 {
            return self.bf16_prefill(batch, lin, x, rows, out);
        }
        lin.check()?;
        check_act(x)?;
        let (k, n) = (lin.in_features, lin.out_features);
        let len = u64::from(rows) * u64::from(k);
        check_view("x", x, x.elem, len)?;
        check_view("out", out, out.elem, u64::from(rows) * u64::from(n))?;
        let planes = self.scratch(batch, Elem::BF16, u64::from(passes) * len)?;
        let sp = self.pipes.pipe(
            FAM_N0D_SPLIT,
            None,
            def_split,
            &[
                ("PASSES", TemplateValue::Int(passes as i32)),
                ("XT", TemplateValue::Type(x.elem)),
            ],
            &[(x.elem, false), (Elem::U32, true)],
            &[Elem::BF16],
        )?;
        self.pipes.launch(
            batch,
            FAM_N0D_SPLIT,
            &sp,
            &[Arg::Buf(x), Arg::scalar_u32(len as u32)],
            &[&planes],
            [len as u32, 1, 1],
            [256, 1, 1],
        )?;
        let (tm, tn, nsg) = (64u32, 64u32, 4u32);
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pp = self.pipes.pipe_with_hints(
            FAM_N0D_PREFILL_SPLIT,
            None,
            def_prefill_split,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("PASSES", TemplateValue::Int(passes as i32)),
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
            FAM_N0D_PREFILL_SPLIT,
            &pp,
            &[
                Arg::Buf(&planes),
                Arg::Buf(&lin.w),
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

    /// Splits `x` (`len` elements, F32/F16/BF16) into `passes` (`1` or `2`) `F16` activation planes
    /// for [`Self::bf16_prefill_half_planes_presplit`]. When `passes == 1 && x.elem == Elem::F16`,
    /// returns `x` directly with zero dispatch.
    pub fn bf16_split_half_planes(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        len: u64,
        passes: u32,
    ) -> Result<View<B>> {
        if !(1..=2).contains(&passes) {
            return Err(KernelError::Shape(format!(
                "half prefill passes {passes} (want 1..=2)"
            )));
        }
        check_act(x)?;
        check_view("x", x, x.elem, len)?;
        if passes == 1 && x.elem == Elem::F16 {
            return Ok(x.clone());
        }
        let planes = self.scratch(batch, Elem::F16, u64::from(passes) * len)?;
        if len == 0 {
            return Ok(planes);
        }
        let sp = self.pipes.pipe(
            FAM_N0D_HALF_SPLIT,
            None,
            def_half_split,
            &[
                ("PASSES", TemplateValue::Int(passes as i32)),
                ("XT", TemplateValue::Type(x.elem)),
            ],
            &[(x.elem, false), (Elem::U32, true)],
            &[Elem::F16],
        )?;
        let n4 = (len as u32).div_ceil(4);
        self.pipes.launch(
            batch,
            FAM_N0D_HALF_SPLIT,
            &sp,
            &[Arg::Buf(x), Arg::scalar_u32(len as u32)],
            &[&planes],
            [n4, 1, 1],
            [256, 1, 1],
        )?;
        Ok(planes)
    }

    /// Dense BF16 prefill over pre-split `passes` (`1` or `2`) `F16` activation planes using mixed
    /// `matmul2d(half, bfloat) -> float`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_prefill_half_planes_presplit(
        &self,
        batch: &mut B::Batch,
        lin: &Bf16DenseLinear<B>,
        planes: &View<B>,
        rows: u32,
        passes: u32,
        out: &View<B>,
    ) -> Result<()> {
        if !(1..=2).contains(&passes) {
            return Err(KernelError::Shape(format!(
                "half prefill passes {passes} (want 1..=2)"
            )));
        }
        if rows == 0 {
            return Err(KernelError::NoRows);
        }
        lin.check()?;
        let (k, n) = (lin.in_features, lin.out_features);
        let len = u64::from(rows) * u64::from(k);
        check_view("planes", planes, Elem::F16, u64::from(passes) * len)?;
        if !out.elem.is_float() {
            return Err(KernelError::BadOutputType(out.elem));
        }
        check_view("out", out, out.elem, u64::from(rows) * u64::from(n))?;
        let (tm, tn, nsg) = if rows <= 32 {
            if n >= 1024 {
                (32u32, 128u32, 4u32)
            } else {
                (32, 64, 2)
            }
        } else {
            (64, 64, 4)
        };
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let pp = self.pipes.pipe_with_hints(
            FAM_N0D_PREFILL_HALF,
            None,
            def_prefill_half,
            &[
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("PASSES", TemplateValue::Int(passes as i32)),
                ("OutT", TemplateValue::Type(out.elem)),
            ],
            &[
                (Elem::F16, false),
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
            FAM_N0D_PREFILL_HALF,
            &pp,
            &[
                Arg::Buf(planes),
                Arg::Buf(&lin.w),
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

    /// Dense BF16 prefill over `passes` (`1` or `2`) `F16` activation planes: splits `x`, then runs
    /// mixed `matmul2d(half, bfloat) -> float`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_prefill_half_planes(
        &self,
        batch: &mut B::Batch,
        lin: &Bf16DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        passes: u32,
        out: &View<B>,
    ) -> Result<()> {
        lin.check()?;
        let len = u64::from(rows) * u64::from(lin.in_features);
        let planes = self.bf16_split_half_planes(batch, x, len, passes)?;
        self.bf16_prefill_half_planes_presplit(batch, lin, &planes, rows, passes, out)
    }

    /// Dense BF16 prefill for a [`Bf16DenseLinear`]: `x` must be BF16 (`matmul2d(bfloat, bfloat)`).
    pub fn bf16_prefill(
        &self,
        batch: &mut B::Batch,
        lin: &Bf16DenseLinear<B>,
        x: &View<B>,
        rows: u32,
        out: &View<B>,
    ) -> Result<()> {
        lin.check()?;
        let tile = if rows <= 32 {
            if lin.out_features >= 2048 {
                (32, 128, 4)
            } else {
                (32, 64, 2)
            }
        } else if lin.out_features <= 1024 {
            // Narrow-N projections (QSA k/v N=512, index_qk N=640, DN a/b N=32, router N=256):
            // 2-SG tiles double core occupancy (+8-13% TF on M5 Max vs 64x64/4).
            (64, 64, 2)
        } else if rows >= 2048 && lin.out_features >= 4096 {
            (64, 128, 4)
        } else if rows >= 4096 && lin.out_features >= 2048 {
            (128, 64, 4)
        } else {
            (64, 64, 4)
        };
        self.n0_bf16_prefill(
            batch,
            &lin.w,
            lin.out_features,
            lin.in_features,
            x,
            rows,
            tile,
            out,
        )
    }
}
