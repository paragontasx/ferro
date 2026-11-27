//! The tanh soft cap: `out = tanh(x / cap) · cap` in FP32, elementwise.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, check_float, count, ty};
use crate::error::{OpsError, Result};

pub(crate) const SOFTCAP: Kdef = Kdef {
    name: "ops_softcap",
    header: "",
    body: include_str!("../msl/softcap.metal"),
    inputs: &["x", "count", "cap"],
    outputs: &["out"],
};

impl<B: Backend> Ops<B> {
    /// `out[i] = OutT(tanh(f32(x[i]) / cap) · cap)`: `x` and `out` of `n` elements, any float types (may be one view).
    pub fn softcap(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        cap: f32,
        out: &View<B>,
    ) -> Result<()> {
        if !(cap.is_finite() && cap > 0.0) {
            return Err(OpsError::Shape(format!("soft cap {cap}")));
        }
        let n = count("softcap", x.len)?;
        let xe = check_float("x", x, x.len)?;
        let oe = check_float("out", out, x.len)?;
        let p = self.pipe(
            &SOFTCAP,
            &[("OutT", ty(oe))],
            &[(xe, false), (Elem::U32, true), (Elem::F32, true)],
            &[oe],
        )?;
        self.launch(
            batch,
            &SOFTCAP,
            &p,
            &[Arg::Buf(x), Arg::scalar_u32(n), Arg::scalar_f32(cap)],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )
    }
}
