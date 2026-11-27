//! The L2 clip per head: `u = v · s` (scaled) or `u = v` (plain), then
//! `u · min(t / (‖u‖ + 1e-6), 1)`, optionally times a per-row factor. FP32; one simdgroup per (row, head).

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::ctx::{Kdef, Ops, check, check_float, count, ty};
use crate::error::{OpsError, Result};

pub(crate) const L2_CLIP: Kdef = Kdef {
    name: "ops_l2_clip",
    header: "",
    body: include_str!("../msl/l2_clip.metal"),
    inputs: &["x", "s", "mult", "heads", "hd", "t"],
    outputs: &["out"],
};

impl<B: Backend> Ops<B> {
    /// `x` `[rows][heads][hd]` any float type; `scale` `[heads][hd]` any float type or none (the plain clip);
    /// `row_mult` F32 `[rows]` or none (multiplied after the clip, a second FP32 rounding); `out` like `x`, any float
    /// type (may be `x`).
    #[allow(clippy::too_many_arguments)]
    pub fn l2_clip(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        heads: u32,
        hd: u32,
        scale: Option<&View<B>>,
        t: f32,
        row_mult: Option<&View<B>>,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 || heads == 0 || hd == 0 || !(t.is_finite() && t > 0.0) {
            return Err(OpsError::Shape(format!(
                "l2 clip of {rows} rows × {heads} heads × {hd}, threshold {t}"
            )));
        }
        let n = u64::from(rows) * u64::from(heads) * u64::from(hd);
        count("l2 clip", n)?;
        let groups = count("l2 clip groups", u64::from(rows) * u64::from(heads))?;
        let xe = check_float("x", x, n)?;
        let oe = check_float("out", out, n)?;
        let se = match scale {
            Some(s) => check_float("scale", s, u64::from(heads) * u64::from(hd))?,
            None => xe,
        };
        if let Some(m) = row_mult {
            check("row_mult", m, Elem::F32, u64::from(rows))?;
        }
        let p = self.pipe(
            &L2_CLIP,
            &[
                ("OutT", ty(oe)),
                ("HAS_S", TemplateValue::Bool(scale.is_some())),
                ("HAS_M", TemplateValue::Bool(row_mult.is_some())),
            ],
            &[
                (xe, false),
                (se, false),
                (row_mult.map_or(xe, |m| m.elem), false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &L2_CLIP,
            &p,
            &[
                Arg::Buf(x),
                Arg::Buf(scale.unwrap_or(x)),
                Arg::Buf(row_mult.unwrap_or(x)),
                Arg::scalar_u32(heads),
                Arg::scalar_u32(hd),
                Arg::scalar_f32(t),
            ],
            &[out],
            [groups * 32, 1, 1],
            [32, 1, 1],
        )
    }
}
