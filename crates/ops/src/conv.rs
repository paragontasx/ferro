//! The depthwise causal conv and its state shift.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, as_bits, check, check_float, count, ty};
use crate::error::{OpsError, Result};

pub(crate) const CONV: Kdef = Kdef {
    name: "ops_conv1d_causal",
    header: "",
    body: include_str!("../msl/conv1d_causal.metal"),
    inputs: &["state", "x", "w", "count", "C", "K"],
    outputs: &["out"],
};
pub(crate) const SHIFT: Kdef = Kdef {
    name: "ops_conv_state_next",
    header: "",
    body: include_str!("../msl/conv_state_next.metal"),
    inputs: &["state", "x", "count", "C", "K", "T"],
    outputs: &["out"],
};

fn dims(t: u32, c: u32, k: u32) -> Result<()> {
    if t == 0 || c == 0 || k < 2 {
        return Err(OpsError::Shape(format!("conv of T {t}, C {c}, K {k}")));
    }
    Ok(())
}

impl<B: Backend> Ops<B> {
    /// `out[t][c] = OutT(Σ_{j<K} f32(win[t+j][c]) · f32(w[c][j]))` over `win = [state; x]`: `state` `[K−1][C]` (zeros
    /// for a new request) and `x` `[T][C]` of one float type, `w` `[C][K]` any float type, `out` `[T][C]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_causal(
        &self,
        batch: &mut B::Batch,
        state: &View<B>,
        x: &View<B>,
        t: u32,
        c: u32,
        k: u32,
        w: &View<B>,
        out: &View<B>,
    ) -> Result<()> {
        dims(t, c, k)?;
        let n = count("conv1d_causal", u64::from(t) * u64::from(c))?;
        let xe = check_float("x", x, u64::from(n))?;
        check("state", state, xe, u64::from(k - 1) * u64::from(c))?;
        let we = check_float("w", w, u64::from(c) * u64::from(k))?;
        let oe = check_float("out", out, u64::from(n))?;
        let p = self.pipe(
            &CONV,
            &[("OutT", ty(oe))],
            &[
                (xe, false),
                (xe, false),
                (we, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &CONV,
            &p,
            &[
                Arg::Buf(state),
                Arg::Buf(x),
                Arg::Buf(w),
                Arg::scalar_u32(n),
                Arg::scalar_u32(c),
                Arg::scalar_u32(k),
            ],
            &[out],
            [n, 1, 1],
            [256, 1, 1],
        )
    }

    /// The last `K−1` rows of `[state; x]` into `out` `[K−1][C]` (a scratch view: the caller copies it into the state
    /// once the conv has read the old one). A bit copy.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_state_next(
        &self,
        batch: &mut B::Batch,
        state: &View<B>,
        x: &View<B>,
        t: u32,
        c: u32,
        k: u32,
        out: &View<B>,
    ) -> Result<()> {
        dims(t, c, k)?;
        let keep = u64::from(k - 1) * u64::from(c);
        let n = count("conv_state_next", keep)?;
        check("x", x, state.elem, u64::from(t) * u64::from(c))?;
        check("state", state, state.elem, keep)?;
        check("out", out, state.elem, keep)?;
        let (sb, xb, ob) = (as_bits(state), as_bits(x), as_bits(out));
        let p = self.pipe(
            &SHIFT,
            &[],
            &[
                (sb.elem, false),
                (xb.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[ob.elem],
        )?;
        self.launch(
            batch,
            &SHIFT,
            &p,
            &[
                Arg::Buf(&sb),
                Arg::Buf(&xb),
                Arg::scalar_u32(n),
                Arg::scalar_u32(c),
                Arg::scalar_u32(k),
                Arg::scalar_u32(t),
            ],
            &[&ob],
            [n, 1, 1],
            [256, 1, 1],
        )
    }
}
