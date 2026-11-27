//! `argmax`: greedy decoding's pick over a row of logits.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, check, count};
use crate::error::{OpsError, Result};

pub(crate) const ARGMAX: Kdef = Kdef {
    name: "ops_argmax",
    header: "",
    body: include_str!("../msl/argmax.metal"),
    inputs: &["x", "n"],
    outputs: &["out"],
};

impl<B: Backend> Ops<B> {
    /// `out[r]`: the index of the largest of `x[r]` (FP32 `[rows][n]`), lowest index on ties, NaN ignored. `out` U32
    /// `[rows]`.
    pub fn argmax(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        n: u32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 || n == 0 {
            return Err(OpsError::Shape(format!("argmax of {rows} rows of {n}")));
        }
        check("x", x, Elem::F32, u64::from(rows) * u64::from(n))?;
        check("out", out, Elem::U32, u64::from(rows))?;
        let p = self.pipe(
            &ARGMAX,
            &[],
            &[(Elem::F32, false), (Elem::U32, true)],
            &[Elem::U32],
        )?;
        let g = self.b.max_group_threads(&p).min(1024);
        let gx = count("argmax", u64::from(rows) * u64::from(g))?;
        self.launch(
            batch,
            &ARGMAX,
            &p,
            &[Arg::Buf(x), Arg::scalar_u32(n)],
            &[out],
            [gx, 1, 1],
            [g, 1, 1],
        )
    }
}
