//! `topk_small`: the router's top-k over at most 4096 FP32 scores per row.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, check, count, only};
use crate::error::{OpsError, Result};

pub(crate) const TOPK: Kdef = Kdef {
    name: "ops_topk_small",
    header: "",
    body: include_str!("../msl/topk_small.metal"),
    inputs: &["x", "n", "k"],
    outputs: &["ids"],
};

pub(crate) const TOPK_VOCAB_PART: Kdef = Kdef {
    name: "ops_topk_vocab_part",
    header: "",
    body: include_str!("../msl/topk_vocab_part.metal"),
    inputs: &["x", "stride", "n", "nparts"],
    outputs: &["ids", "vals", "pstats"],
};

pub(crate) const TOPK_VOCAB_MERGE: Kdef = Kdef {
    name: "ops_topk_vocab_merge",
    header: "",
    body: include_str!("../msl/topk_vocab_merge.metal"),
    inputs: &["pids", "pvals", "pstats", "nparts"],
    outputs: &["ids", "vals", "stats"],
};

/// The largest row `topk_small` takes (its threadgroup holds the row).
pub const TOPK_MAX_N: u32 = 4096;
/// The largest k for `topk_small`.
pub const TOPK_MAX_K: u32 = 32;
/// The largest k for `topk_vocab` / `topk_vocab_with_stats`.
pub const TOPK_VOCAB_MAX_K: u32 = 64;
/// Number of F32 partition statistics emitted per row by `topk_vocab_with_stats`:
/// `[max_logit, sum_exp_t1, sum_exp_t2]`.
pub const TOPK_VOCAB_STATS_LEN: u32 = 3;
/// Stretch size per threadgroup in `topk_vocab` stage 1.
pub const TOPK_VOCAB_STRETCH: u32 = 4096;
/// Largest vocabulary width accepted by `topk_vocab` (`64 * 4096 = 262,144`).
pub const TOPK_VOCAB_MAX_N: u32 = 64 * TOPK_VOCAB_STRETCH;

impl<B: Backend> Ops<B> {
    /// `ids[r][0..k]`: the indices of the `k` largest of `x[r]` (FP32 `[rows][n]`), best first by (value descending,
    /// index ascending); a NaN is taken only when nothing else is left. `ids` U32 `[rows][k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_small(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        n: u32,
        k: u32,
        ids: &View<B>,
    ) -> Result<()> {
        if rows == 0 || n == 0 || n > TOPK_MAX_N || k == 0 || k > TOPK_MAX_K || k > n {
            return Err(OpsError::Shape(format!(
                "topk_small: {rows} rows of {n}, k {k} (n ≤ {TOPK_MAX_N}, k ≤ {TOPK_MAX_K}, k ≤ n)"
            )));
        }
        check("x", x, Elem::F32, u64::from(rows) * u64::from(n))?;
        check("ids", ids, Elem::U32, u64::from(rows) * u64::from(k))?;
        let split = rows == 1;
        let p = self.pipe(
            &TOPK,
            &[(
                "SPLIT",
                gpu_rt::TemplateValue::Int(if split { 32 } else { 1 }),
            )],
            &[(Elem::F32, false), (Elem::U32, true), (Elem::U32, true)],
            &[Elem::U32],
        )?;
        let cap = if rows > 1 { 256 } else { 1024 };
        let g = self.b.max_group_threads(&p).min(cap);
        let gx = count("topk_small", u64::from(rows) * u64::from(g))?;
        self.launch(
            batch,
            &TOPK,
            &p,
            &[Arg::Buf(x), Arg::scalar_u32(n), Arg::scalar_u32(k)],
            &[ids],
            [gx, 1, 1],
            [g, 1, 1],
        )
    }

    /// Two-stage vocabulary top-k over FP32 or FP16 `x` (`[rows][stride]`, scanning columns `0..n` with `stride >= n`,
    /// `k <= 64`, `n <= 262,144`): writes exact sorted `(ids, vals)` (`U32` / `F32` `[rows][k]`) by `(value descending,
    /// index ascending)`, with `ids[r * k]` equal to [`Ops::argmax`] (lowest index on ties, `NaN` last).
    #[allow(clippy::too_many_arguments)]
    pub fn topk_vocab(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        stride: u32,
        n: u32,
        k: u32,
        ids: &View<B>,
        vals: &View<B>,
    ) -> Result<()> {
        if rows == 0 {
            return Err(OpsError::Shape(format!(
                "topk_vocab: {rows} rows of {n} (stride {stride}), k {k} (k ≤ {TOPK_VOCAB_MAX_K}, k ≤ n ≤ {TOPK_VOCAB_MAX_N}, stride ≥ n)"
            )));
        }
        let stats = self.scratch(
            batch,
            Elem::F32,
            u64::from(rows) * u64::from(TOPK_VOCAB_STATS_LEN),
        )?;
        self.topk_vocab_with_stats(batch, x, rows, stride, n, k, ids, vals, &stats)
    }

    /// Two-stage vocabulary top-k over FP32 or FP16 `x` (`[rows][stride]`, scanning columns `0..n` with `stride >= n`,
    /// `k <= 64`, `n <= 262,144`), also writing per-row full-vocab online partition statistics
    /// `stats` (`F32 [rows][3]`: `[max_logit, sum_exp_t1, sum_exp_t2]` over all finite logits in `0..n`).
    /// All outputs (`ids`, `vals`, `stats`) remain exact `U32`/`F32`.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_vocab_with_stats(
        &self,
        batch: &mut B::Batch,
        x: &View<B>,
        rows: u32,
        stride: u32,
        n: u32,
        k: u32,
        ids: &View<B>,
        vals: &View<B>,
        stats: &View<B>,
    ) -> Result<()> {
        if rows == 0
            || n == 0
            || n > TOPK_VOCAB_MAX_N
            || stride < n
            || k == 0
            || k > TOPK_VOCAB_MAX_K
            || k > n
        {
            return Err(OpsError::Shape(format!(
                "topk_vocab: {rows} rows of {n} (stride {stride}), k {k} (k ≤ {TOPK_VOCAB_MAX_K}, k ≤ n ≤ {TOPK_VOCAB_MAX_N}, stride ≥ n)"
            )));
        }
        only("x", x.elem, &[Elem::F32, Elem::F16])?;
        check("x", x, x.elem, u64::from(rows) * u64::from(stride))?;
        check("ids", ids, Elem::U32, u64::from(rows) * u64::from(k))?;
        check("vals", vals, Elem::F32, u64::from(rows) * u64::from(k))?;
        check(
            "stats",
            stats,
            Elem::F32,
            u64::from(rows) * u64::from(TOPK_VOCAB_STATS_LEN),
        )?;
        let parts = n.div_ceil(TOPK_VOCAB_STRETCH);
        let pn = u64::from(rows) * u64::from(parts) * u64::from(k);
        let psn = u64::from(rows) * u64::from(parts) * u64::from(TOPK_VOCAB_STATS_LEN);
        let pids = self.scratch(batch, Elem::U32, pn)?;
        let pvals = self.scratch(batch, Elem::F32, pn)?;
        let pstats = self.scratch(batch, Elem::F32, psn)?;
        let kt = [("K", gpu_rt::TemplateValue::Int(k as i32))];
        let p1 = self.pipe(
            &TOPK_VOCAB_PART,
            &kt,
            &[
                (x.elem, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[Elem::U32, Elem::F32, Elem::F32],
        )?;
        let gx1 = count("topk_vocab.part", 256 * u64::from(parts))?;
        self.launch(
            batch,
            &TOPK_VOCAB_PART,
            &p1,
            &[
                Arg::Buf(x),
                Arg::scalar_u32(stride),
                Arg::scalar_u32(n),
                Arg::scalar_u32(parts),
            ],
            &[&pids, &pvals, &pstats],
            [gx1, rows, 1],
            [256, 1, 1],
        )?;
        let p2 = self.pipe(
            &TOPK_VOCAB_MERGE,
            &kt,
            &[
                (Elem::U32, false),
                (Elem::F32, false),
                (Elem::F32, false),
                (Elem::U32, true),
            ],
            &[Elem::U32, Elem::F32, Elem::F32],
        )?;
        let gx2 = count("topk_vocab.merge", 256 * u64::from(rows))?;
        self.launch(
            batch,
            &TOPK_VOCAB_MERGE,
            &p2,
            &[
                Arg::Buf(&pids),
                Arg::Buf(&pvals),
                Arg::Buf(&pstats),
                Arg::scalar_u32(parts),
            ],
            &[ids, vals, stats],
            [gx2, 1, 1],
            [256, 1, 1],
        )
    }
}
