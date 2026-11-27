//! Depth attention: a softmax over at most 5 stacked rows of one token, read by at most 4
//! learned queries, in FP32. One threadgroup per (row, query) with a fixed reduction order, so a row's bytes never
//! depend on other rows or on the row count.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, check, check_float, count, ty};
use crate::error::{OpsError, Result};

pub(crate) const DEPTH: Kdef = Kdef {
    name: "ops_depth_attn",
    header: "",
    body: include_str!("../msl/depth_attn.metal"),
    inputs: &["stack", "part", "q", "nb", "rows", "d", "nq", "scale"],
    outputs: &["out"],
};

/// Most stacked rows besides the partial.
pub const DEPTH_MAX_BLOCKS: u32 = 4;
/// Most queries in one call.
pub const DEPTH_MAX_QUERIES: u32 = 4;

impl<B: Backend> Ops<B> {
    /// `out[row][qi] = Σ_i softmax_i(rowᵢ · q[qi] · scale) · rowᵢ` over `rowᵢ ∈ stack[0..nb][row] ++ [part[row]]`.
    /// `stack` `[nb][rows][d]` (ignored when `nb` is 0; any view of its type then), `part` `[rows][d]` of the same
    /// float type, `q` `[nq][d]` any float type, `out` `[rows][nq][d]` BF16 or F32. `nb ≤ 4`, `1 ≤ nq ≤ 4`.
    #[allow(clippy::too_many_arguments)]
    pub fn depth_attn(
        &self,
        batch: &mut B::Batch,
        stack: &View<B>,
        nb: u32,
        part: &View<B>,
        rows: u32,
        d: u32,
        q: &View<B>,
        nq: u32,
        scale: f32,
        out: &View<B>,
    ) -> Result<()> {
        if rows == 0 || d == 0 || nq == 0 || nq > DEPTH_MAX_QUERIES || nb > DEPTH_MAX_BLOCKS {
            return Err(OpsError::Shape(format!(
                "depth attention of {rows} rows × {d}, {nb} blocks, {nq} queries"
            )));
        }
        let n = u64::from(rows) * u64::from(d);
        count("depth rows", n * u64::from(nb.max(nq)))?;
        let pe = check_float("part", part, n)?;
        if nb > 0 {
            check("stack", stack, pe, n * u64::from(nb))?;
        } else if stack.elem != pe {
            return Err(OpsError::BadType {
                what: "stack",
                elem: stack.elem,
            });
        }
        let qe = check_float("q", q, u64::from(nq) * u64::from(d))?;
        let oe = check_float("out", out, n * u64::from(nq))?;
        crate::ctx::only("out", oe, &[Elem::BF16, Elem::F32])?;
        let p = self.pipe(
            &DEPTH,
            &[("OutT", ty(oe))],
            &[
                (pe, false),
                (pe, false),
                (qe, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::F32, true),
            ],
            &[oe],
        )?;
        self.launch(
            batch,
            &DEPTH,
            &p,
            &[
                Arg::Buf(stack),
                Arg::Buf(part),
                Arg::Buf(q),
                Arg::scalar_u32(nb),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(d),
                Arg::scalar_u32(nq),
                Arg::scalar_f32(scale),
            ],
            &[out],
            [rows * 256, nq, 1],
            [256, 1, 1],
        )
    }
}
