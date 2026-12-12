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

const ARGMAX_PART: Kdef = Kdef {
    name: "ops_argmax_part",
    header: "#define OPS_ARGMAX_PART 1\n",
    body: include_str!("../msl/argmax.metal"),
    inputs: &["x", "n", "nparts"],
    outputs: &["part_k", "part_i"],
};

const ARGMAX_MERGE: Kdef = Kdef {
    name: "ops_argmax",
    header: "#define OPS_ARGMAX_MERGE 1\n",
    body: include_str!("../msl/argmax.metal"),
    inputs: &["part_k", "part_i", "nparts"],
    outputs: &["out"],
};

/// Two-stage parallel argmax threshold: above this width, split across all GPU cores.
const PARALLEL_ARGMAX_MIN_N: u32 = 8192;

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
        if n >= PARALLEL_ARGMAX_MIN_N {
            let nparts = n.div_ceil(4096).clamp(2, 128);
            let total_parts = u64::from(rows) * u64::from(nparts);
            let part_k = self.scratch(batch, Elem::U32, total_parts)?;
            let part_i = self.scratch(batch, Elem::U32, total_parts)?;
            let p_part = self.pipe(
                &ARGMAX_PART,
                &[],
                &[(Elem::F32, false), (Elem::U32, true), (Elem::U32, true)],
                &[Elem::U32, Elem::U32],
            )?;
            let g_part = (self.b.max_group_threads(&p_part).min(256) / 32 * 32).max(32);
            let gx_part = count("argmax_part", u64::from(nparts) * u64::from(g_part))?;
            self.launch(
                batch,
                &ARGMAX_PART,
                &p_part,
                &[Arg::Buf(x), Arg::scalar_u32(n), Arg::scalar_u32(nparts)],
                &[&part_k, &part_i],
                [gx_part, rows, 1],
                [g_part, 1, 1],
            )?;
            let p_merge = self.pipes.pipe(
                ARGMAX_MERGE.name,
                Some("merge"),
                || ARGMAX_MERGE.def(),
                &[],
                &[(Elem::U32, false), (Elem::U32, false), (Elem::U32, true)],
                &[Elem::U32],
            )?;
            let g_merge = (self.b.max_group_threads(&p_merge).min(128) / 32 * 32).max(32);
            let gx_merge = count("argmax_merge", u64::from(rows) * u64::from(g_merge))?;
            return self.launch(
                batch,
                &ARGMAX_MERGE,
                &p_merge,
                &[
                    Arg::Buf(&part_k),
                    Arg::Buf(&part_i),
                    Arg::scalar_u32(nparts),
                ],
                &[out],
                [gx_merge, 1, 1],
                [g_merge, 1, 1],
            );
        }
        let p = self.pipe(
            &ARGMAX,
            &[],
            &[(Elem::F32, false), (Elem::U32, true)],
            &[Elem::U32],
        )?;
        let g = (self.b.max_group_threads(&p).min(1024) / 32 * 32).max(32);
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
