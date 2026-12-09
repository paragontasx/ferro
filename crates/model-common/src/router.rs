//! The sigmoid router: FP32 logits, sigmoid scores, the correction bias picks the experts and does not enter the
//! weights (`s / (Σs + eps) · factor`). One kernel at every row count, so decode and prefill rows route alike.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};
use safetensors_mmap::Dtype;

use crate::defs::{
    ROUTER_LOGITS, ROUTER_LOGITS_NAX, ROUTER_PREFILL_FUSED_NAX, ROUTER_SPLIT_HALF,
    ROUTER_TOPK_BUCKET, ROUTER_TOPK_WEIGHTS, ROUTER_WEIGHTS, grid, int, ty,
};
use crate::error::{ModelError, Result};
use crate::linear::Cx;
use crate::source::{PLAIN, WeightSource};
use crate::upload::Uploader;

pub struct Router<B: Backend> {
    /// `[experts][hidden]`, any float type as stored.
    pub w: View<B>,
    /// F32 `[experts]`.
    pub bias: View<B>,
    pub experts: u32,
    pub hidden: u32,
    pub top: u32,
    pub factor: f32,
    pub norm: bool,
    /// Added to the weight denominator `Σs` when `norm` (Inkling 2: `1e-20`).
    pub eps: f32,
}

/// What `Router::load` reads and how the router weighs: the family fills it from its config.
#[derive(Clone, Debug, PartialEq)]
pub struct RouterSpec {
    /// The `[experts][hidden]` matrix.
    pub weight: String,
    /// The F32 `[experts]` selection bias.
    pub bias: String,
    pub experts: u32,
    pub hidden: u32,
    pub top: u32,
    pub factor: f32,
    pub norm: bool,
    pub eps: f32,
}

/// One routing: expert ids U32 `[rows][top]` (best first) and their weights F32 `[rows][top]`; `scores` and `sel` are
/// the sigmoid scores and the biased selection scores, F32 `[rows][experts]`.
pub struct Routing<B: Backend> {
    pub ids: View<B>,
    pub weights: View<B>,
    pub scores: View<B>,
    pub sel: View<B>,
}

/// Pre-planned expert bucket buffers returned by [`Router::route_with_buckets`] for `2 <= rows <= 64`.
pub struct RoutedBuckets<B: Backend> {
    pub b_exp: View<B>,
    pub b_cnt: View<B>,
    pub b_rows: View<B>,
    pub b_slots: View<B>,
    pub max_cnt: u32,
}

impl<B: Backend> RoutedBuckets<B> {
    pub fn as_hrnax(&self) -> hrnax_kernels::DecodeBuckets<'_, B> {
        hrnax_kernels::DecodeBuckets {
            b_exp: &self.b_exp,
            b_cnt: &self.b_cnt,
            b_rows: &self.b_rows,
            b_slots: &self.b_slots,
            max_cnt: self.max_cnt,
        }
    }
}

fn router_tile(rows: u32, experts: u32) -> (u32, u32, u32, u32) {
    // Keep TE=1 and TG=128 (4 SGs) for decode/verify row counts (<= 16) on E<=256 so M5 Max spreads
    // all E=128 experts across 32 threadgroups (instead of 4 TGs at TE=4) while still reusing each
    // weight across all rows in the tile (0-ULP identical lane reduction order to ops::matmul).
    if rows <= 16 && experts <= 256 {
        match rows {
            1 => (1, 1, 8, 128),
            2 => (2, 1, 8, 128),
            _ => (4, 1, 4, 128),
        }
    } else {
        let (tr, te, un) = ops::matmul::matmul_tile(rows);
        (tr, te, un, 256)
    }
}

impl<B: Backend> Router<B> {
    /// The weight (any plain float type) and the F32 bias named by `spec`.
    pub fn load(src: &dyn WeightSource, up: &Uploader<B>, spec: &RouterSpec) -> Result<Self> {
        let e = spec.experts;
        Ok(Router {
            w: up.plain(
                src,
                &spec.weight,
                PLAIN,
                &[u64::from(e), u64::from(spec.hidden)],
            )?,
            bias: up.plain(src, &spec.bias, &[Dtype::F32], &[u64::from(e)])?,
            experts: e,
            hidden: spec.hidden,
            top: spec.top,
            factor: spec.factor,
            norm: spec.norm,
            eps: spec.eps,
        })
    }

    /// N8 for `x` `[rows][hidden]` (any float type): scratch views leased to `batch`.
    pub fn route(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
    ) -> Result<Routing<B>> {
        self.route_impl(cx, batch, x, rows, false)
    }

    /// Prefill variant of [`Self::route`]: uses NAX `matmul2d(half x2, bfloat)` on all prefill
    /// row counts when `cx.has_nax() && w.elem == Elem::BF16 && hidden % 128 == 0` (22-bit FP32
    /// precision, 0-ULP chunk-invariant across `1..=2048` rows).
    pub fn route_prefill(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
    ) -> Result<Routing<B>> {
        let use_nax = cx.has_nax() && self.w.elem == Elem::BF16 && self.hidden.is_multiple_of(128);
        self.route_impl(cx, batch, x, rows, use_nax)
    }

    fn route_impl(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        use_nax: bool,
    ) -> Result<Routing<B>> {
        let r = u64::from(rows);
        let e = u64::from(self.experts);
        if x.len != r * u64::from(self.hidden) || !x.elem.is_float() || rows == 0 {
            return Err(ModelError::Shape(format!(
                "router x: {} × {:?} for {rows} rows",
                x.len, x.elem
            )));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(ModelError::Shape(format!(
                "router eps {}: not a finite value ≥ 0",
                self.eps
            )));
        }
        grid("router scores", r * e)?;
        grid("router x", r * u64::from(self.hidden))?;
        let scores = cx.scratch(batch, Elem::F32, r * e)?;
        let sel = cx.scratch(batch, Elem::F32, r * e)?;
        if use_nax {
            let len = r * u64::from(self.hidden);
            let planes = cx.scratch(batch, Elem::F16, 2 * len)?;
            let sp = ROUTER_SPLIT_HALF.pipe(
                cx,
                &[("XT", ty(x.elem))],
                &[(x.elem, false), (Elem::U32, true)],
                &[Elem::F16],
            )?;
            ROUTER_SPLIT_HALF.launch(
                cx,
                batch,
                &sp,
                &[Arg::Buf(x), Arg::scalar_u32(len as u32)],
                &[&planes],
                [grid("router split", len / 4)?, 1, 1],
                [256, 1, 1],
            )?;
            if self.experts <= 128 && self.top <= 16 {
                let ids = cx.scratch(batch, Elem::U32, r * u64::from(self.top))?;
                let weights = cx.scratch(batch, Elem::F32, r * u64::from(self.top))?;
                let p = ROUTER_PREFILL_FUSED_NAX.pipe(
                    cx,
                    &[
                        ("E", int(self.experts)),
                        ("IN", int(self.hidden)),
                        ("TOP", int(self.top)),
                        ("NORM", TemplateValue::Bool(self.norm)),
                    ],
                    &[
                        (self.w.elem, false),
                        (Elem::F16, false),
                        (Elem::F32, false),
                        (Elem::U32, true),
                        (Elem::F32, true),
                        (Elem::F32, true),
                    ],
                    &[Elem::F32, Elem::F32, Elem::U32, Elem::F32],
                )?;
                ROUTER_PREFILL_FUSED_NAX.launch(
                    cx,
                    batch,
                    &p,
                    &[
                        Arg::Buf(&self.w),
                        Arg::Buf(&planes),
                        Arg::Buf(&self.bias),
                        Arg::scalar_u32(rows),
                        Arg::scalar_f32(self.factor),
                        Arg::scalar_f32(self.eps),
                    ],
                    &[&scores, &sel, &ids, &weights],
                    [
                        grid(
                            "router prefill fused nax",
                            u64::from(rows.div_ceil(32)) * 256,
                        )?,
                        1,
                        1,
                    ],
                    [256, 1, 1],
                )?;
                return Ok(Routing {
                    ids,
                    weights,
                    scores,
                    sel,
                });
            }
            let p = ROUTER_LOGITS_NAX.pipe(
                cx,
                &[("E", int(self.experts)), ("IN", int(self.hidden))],
                &[
                    (self.w.elem, false),
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U32, true),
                ],
                &[Elem::F32, Elem::F32],
            )?;
            ROUTER_LOGITS_NAX.launch(
                cx,
                batch,
                &p,
                &[
                    Arg::Buf(&self.w),
                    Arg::Buf(&planes),
                    Arg::Buf(&self.bias),
                    Arg::scalar_u32(rows),
                ],
                &[&scores, &sel],
                [
                    grid(
                        "router logits nax",
                        u64::from(self.experts.div_ceil(64)) * 128,
                    )?,
                    rows.div_ceil(32),
                    1,
                ],
                [128, 1, 1],
            )?;
        } else {
            let (tr, te, un, tg_x) = router_tile(rows, self.experts);
            let gx = grid("router logits", u64::from(self.experts.div_ceil(te)) * 32)?;
            let p = ROUTER_LOGITS.pipe(
                cx,
                &[
                    ("E", int(self.experts)),
                    ("IN", int(self.hidden)),
                    ("TR", int(tr)),
                    ("TE", int(te)),
                    ("UNROLL", int(un)),
                ],
                &[
                    (self.w.elem, false),
                    (x.elem, false),
                    (Elem::F32, false),
                    (Elem::U32, true),
                ],
                &[Elem::F32, Elem::F32],
            )?;
            ROUTER_LOGITS.launch(
                cx,
                batch,
                &p,
                &[
                    Arg::Buf(&self.w),
                    Arg::Buf(x),
                    Arg::Buf(&self.bias),
                    Arg::scalar_u32(rows),
                ],
                &[&scores, &sel],
                [gx, rows.div_ceil(tr), 1],
                [tg_x, 1, 1],
            )?;
        }
        let ids = cx.scratch(batch, Elem::U32, r * u64::from(self.top))?;
        let weights = cx.scratch(batch, Elem::F32, r * u64::from(self.top))?;
        if self.experts <= 256 && self.top <= 16 {
            let tg = 32u32;
            let q = ROUTER_TOPK_WEIGHTS.pipe(
                cx,
                &[
                    ("E", int(self.experts)),
                    ("TOP", int(self.top)),
                    ("NORM", TemplateValue::Bool(self.norm)),
                ],
                &[
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (Elem::F32, true),
                    (Elem::F32, true),
                ],
                &[Elem::U32, Elem::F32],
            )?;
            ROUTER_TOPK_WEIGHTS.launch(
                cx,
                batch,
                &q,
                &[
                    Arg::Buf(&sel),
                    Arg::Buf(&scores),
                    Arg::scalar_f32(self.factor),
                    Arg::scalar_f32(self.eps),
                ],
                &[&ids, &weights],
                [grid("router topk weights", r * u64::from(tg))?, 1, 1],
                [tg, 1, 1],
            )?;
            return Ok(Routing {
                ids,
                weights,
                scores,
                sel,
            });
        }
        cx.ops
            .topk_small(batch, &sel, rows, self.experts, self.top, &ids)?;
        let q = ROUTER_WEIGHTS.pipe(
            cx,
            &[
                ("E", int(self.experts)),
                ("TOP", int(self.top)),
                ("NORM", TemplateValue::Bool(self.norm)),
            ],
            &[
                (Elem::F32, false),
                (Elem::U32, false),
                (Elem::F32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[Elem::F32],
        )?;
        ROUTER_WEIGHTS.launch(
            cx,
            batch,
            &q,
            &[
                Arg::Buf(&scores),
                Arg::Buf(&ids),
                Arg::scalar_f32(self.factor),
                Arg::scalar_u32(rows),
                Arg::scalar_f32(self.eps),
            ],
            &[&weights],
            [rows, 1, 1],
            [64, 1, 1],
        )?;
        Ok(Routing {
            ids,
            weights,
            scores,
            sel,
        })
    }

    /// Like [`Self::route`], fusing `router_topk_weights` + HR-NAX decode bucket planning into ONE
    /// dispatch when `2 <= rows <= 64` (`DECODE_BUCKET_CAP`), `experts <= 256`, and `top <= 16`
    /// (0-ULP byte-identical).
    pub fn route_with_buckets(
        &self,
        cx: &Cx<B>,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
    ) -> Result<(Routing<B>, Option<RoutedBuckets<B>>)> {
        if !(2..=hrnax_kernels::DECODE_BUCKET_CAP).contains(&rows)
            || self.experts > 256
            || self.top > 16
        {
            return Ok((self.route(cx, batch, x, rows)?, None));
        }
        let r = u64::from(rows);
        let e = u64::from(self.experts);
        if x.len != r * u64::from(self.hidden) || !x.elem.is_float() {
            return Err(ModelError::Shape(format!(
                "router x: {} × {:?} for {rows} rows",
                x.len, x.elem
            )));
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(ModelError::Shape(format!(
                "router eps {}: not a finite value ≥ 0",
                self.eps
            )));
        }
        let (tr, te, un, tg_x) = router_tile(rows, self.experts);
        let gx = grid("router logits", u64::from(self.experts.div_ceil(te)) * 32)?;
        grid("router scores", r * e)?;
        grid("router x", r * u64::from(self.hidden))?;
        let scores = cx.scratch(batch, Elem::F32, r * e)?;
        let sel = cx.scratch(batch, Elem::F32, r * e)?;
        let p = ROUTER_LOGITS.pipe(
            cx,
            &[
                ("E", int(self.experts)),
                ("IN", int(self.hidden)),
                ("TR", int(tr)),
                ("TE", int(te)),
                ("UNROLL", int(un)),
            ],
            &[
                (self.w.elem, false),
                (x.elem, false),
                (Elem::F32, false),
                (Elem::U32, true),
            ],
            &[Elem::F32, Elem::F32],
        )?;
        ROUTER_LOGITS.launch(
            cx,
            batch,
            &p,
            &[
                Arg::Buf(&self.w),
                Arg::Buf(x),
                Arg::Buf(&self.bias),
                Arg::scalar_u32(rows),
            ],
            &[&scores, &sel],
            [gx, rows.div_ceil(tr), 1],
            [tg_x, 1, 1],
        )?;

        let ns = r * u64::from(self.top);
        let max_cnt = rows
            .next_power_of_two()
            .clamp(2, hrnax_kernels::DECODE_BUCKET_CAP);
        let max_r = if rows <= 16 {
            16u32
        } else if rows <= 32 {
            32u32
        } else {
            64u32
        };
        assert!(
            rows <= max_r,
            "route_with_buckets rows={rows} exceeds MAX_R={max_r}"
        );
        let ids = cx.scratch(batch, Elem::U32, ns)?;
        let weights = cx.scratch(batch, Elem::F32, ns)?;
        let b_exp = cx.scratch(batch, Elem::U32, ns)?;
        let b_cnt = cx.scratch(batch, Elem::U32, ns)?;
        let b_rows = cx.scratch(batch, Elem::U32, ns * u64::from(max_cnt))?;
        let b_slots = cx.scratch(batch, Elem::U32, ns * u64::from(max_cnt))?;
        let q = ROUTER_TOPK_BUCKET.pipe(
            cx,
            &[
                ("E", int(self.experts)),
                ("TOP", int(self.top)),
                ("CAP", int(max_cnt)),
                ("MAX_R", int(max_r)),
                ("NORM", TemplateValue::Bool(self.norm)),
            ],
            &[
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
                (Elem::F32, true),
                (Elem::F32, true),
            ],
            &[
                Elem::U32,
                Elem::F32,
                Elem::U32,
                Elem::U32,
                Elem::U32,
                Elem::U32,
            ],
        )?;
        ROUTER_TOPK_BUCKET.launch(
            cx,
            batch,
            &q,
            &[
                Arg::Buf(&sel),
                Arg::Buf(&scores),
                Arg::scalar_u32(rows),
                Arg::scalar_f32(self.factor),
                Arg::scalar_f32(self.eps),
            ],
            &[&ids, &weights, &b_exp, &b_cnt, &b_rows, &b_slots],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        Ok((
            Routing {
                ids,
                weights,
                scores,
                sel,
            },
            Some(RoutedBuckets {
                b_exp,
                b_cnt,
                b_rows,
                b_slots,
                max_cnt,
            }),
        ))
    }
}
