//! `rms_norm` and `layer_norm`. One threadgroup per row with a fixed
//! reduction order, so a row's bytes never depend on other rows.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::ctx::{Kdef, Ops, check_float, count, only, ty};
use crate::error::{OpsError, Result};

pub(crate) const RMS: Kdef = Kdef {
    name: "ops_rms_norm",
    header: "",
    body: include_str!("../msl/rms_norm.metal"),
    inputs: &["x", "w", "d", "eps"],
    outputs: &["out"],
};
pub(crate) const LAYER: Kdef = Kdef {
    name: "ops_layer_norm",
    header: "",
    body: include_str!("../msl/layer_norm.metal"),
    inputs: &["x", "w", "b", "d", "eps"],
    outputs: &["out"],
};

fn rows_check(rows: u32, d: u32) -> Result<()> {
    if rows == 0 || d == 0 {
        return Err(OpsError::Shape(format!("norm of {rows} rows × {d}")));
    }
    count("norm elements", u64::from(rows) * u64::from(d)).map(|_| ())
}

impl<B: Backend> Ops<B> {
    /// RMS norm over the last axis: `x` BF16 or F32 `[rows][d]`, `out` BF16 or F32; `weight` `[d]` any float type, or
    /// none (then `out = OutT(x · inv)`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        d: u32,
        weight: Option<&View<B>>,
        eps: f32,
        out: &View<B>,
    ) -> Result<()> {
        rows_check(rows, d)?;
        let n = u64::from(rows) * u64::from(d);
        let xe = check_float("x", x, n)?;
        only("x", xe, &[Elem::BF16, Elem::F32])?;
        let oe = check_float("out", out, n)?;
        only("out", oe, &[Elem::BF16, Elem::F32])?;
        let we = match weight {
            Some(w) => check_float("weight", w, u64::from(d))?,
            None => xe,
        };
        let p = self.pipe(
            &RMS,
            &[
                ("OutT", ty(oe)),
                ("HAS_W", TemplateValue::Bool(weight.is_some())),
            ],
            &[
                (xe, false),
                (we, false),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &RMS,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(weight.unwrap_or(x)),
                Arg::scalar_u32(d),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }

    /// Layer norm over the last axis with weight and bias: `x` `[rows][d]`, `w` and `b` `[d]`, any float types.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        d: u32,
        w: &View<B>,
        b: &View<B>,
        eps: f32,
        out: &View<B>,
    ) -> Result<()> {
        rows_check(rows, d)?;
        let n = u64::from(rows) * u64::from(d);
        let xe = check_float("x", x, n)?;
        let oe = check_float("out", out, n)?;
        let we = check_float("w", w, u64::from(d))?;
        let be = check_float("b", b, u64::from(d))?;
        let p = self.pipe(
            &LAYER,
            &[("OutT", ty(oe))],
            &[
                (xe, false),
                (we, false),
                (be, false),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &LAYER,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::Buf(b),
                Arg::scalar_u32(d),
                Arg::scalar_f32(eps),
            ],
            &[out],
            [rows * 256, 1, 1],
            [256, 1, 1],
        )
    }
}
