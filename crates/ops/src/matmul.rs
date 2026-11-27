//! `matmul`: a plain-weight (F16, BF16 or F32 as stored) matrix product, grouped. One kernel at
//! every row count and in both phases. Each (row, group, output) sum is E2's, to the byte (lane order and `simd_sum`'s
//! butterfly); one simdgroup keeps a tile of rows × outputs of such sums side by side, so a weight load serves several
//! rows and an input load several outputs. A row's bytes never depend on other rows (E2-D2).

use gpu_rt::{Arg, Backend, TemplateValue, View};

use crate::ctx::{Kdef, Ops, PlainWeight, check_float, count, ty};
use crate::error::{OpsError, Result};

pub(crate) const MATMUL: Kdef = Kdef {
    name: "ops_matmul",
    header: "",
    body: include_str!("../msl/matmul.metal"),
    inputs: &["w", "x", "rows"],
    outputs: &["y"],
};

/// E2's kernel (one simdgroup per output), kept as the reference the tiled one is tested against.
pub(crate) const MATMUL_E2: Kdef = Kdef {
    name: "ops_matmul_e2",
    header: "",
    body: include_str!("../msl/matmul_e2.metal"),
    inputs: &["w", "x"],
    outputs: &["y"],
};

fn int(v: u32) -> TemplateValue {
    TemplateValue::Int(v as i32)
}

/// The tile one simdgroup owns, `(rows, outputs, unroll)`, by row count only (bytes depend on none of them).
pub fn matmul_tile(rows: u32) -> (u32, u32, u32) {
    match rows {
        1 => (1, 1, 8),
        2 => (2, 1, 8),
        3 | 4 => (4, 1, 4),
        // Many rows (including 7–8 row DFlash2 blocks and prefill): 8 × 4 reads each weight once per 8 rows without
        // spilling registers.
        _ => (8, 4, 1),
    }
}

impl<B: Backend> Ops<B> {
    fn matmul_checks(
        &self,
        w: &PlainWeight<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<(gpu_rt::Elem, gpu_rt::Elem)> {
        w.check()?;
        if rows == 0 {
            return Err(OpsError::Shape("matmul of zero rows".into()));
        }
        for (what, v) in [
            ("in_features", w.in_features),
            ("out_features", w.out_features),
            ("groups", w.groups),
        ] {
            if v > i32::MAX as u32 {
                return Err(OpsError::Shape(format!("matmul {what} = {v}")));
            }
        }
        let g = u64::from(w.groups);
        let xe = check_float("x", x, u64::from(rows) * g * u64::from(w.in_features))?;
        let ye = check_float("y", y, u64::from(rows) * g * u64::from(w.out_features))?;
        Ok((xe, ye))
    }

    /// `y[r][g][o] = OutT(Σ_i f32(W[g][o][i]) · f32(x[r][g][i]))` with FP32 accumulation: `x` `[rows][groups][in]`,
    /// `y` `[rows][groups][out]`, float types.
    pub fn matmul(
        &self,
        batch: &mut B::Batch,
        w: &PlainWeight<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        let (xe, ye) = self.matmul_checks(w, x, rows, y)?;
        let (tr, to, un) = matmul_tile(rows);
        let gx = count(
            "matmul outputs",
            u64::from(w.out_features.div_ceil(to)) * 32,
        )?;
        let p = self.pipe(
            &MATMUL,
            &[
                ("OutT", ty(ye)),
                ("IN", int(w.in_features)),
                ("OUT", int(w.out_features)),
                ("GROUPS", int(w.groups)),
                ("TR", int(tr)),
                ("TO", int(to)),
                ("UNROLL", int(un)),
            ],
            &[(w.w.elem, false), (xe, false), (gpu_rt::Elem::U32, true)],
            &[ye],
        )?;
        self.launch(
            batch,
            &MATMUL,
            &p,
            &[Arg::Buf(&w.w), Arg::Buf(x), Arg::scalar_u32(rows)],
            &[y],
            [gx, w.groups, rows.div_ceil(tr)],
            [256, 1, 1],
        )
    }

    /// Test reference: E2's `matmul` kernel, one simdgroup per (row, group, output). Same contract and bytes as
    /// [`Ops::matmul`].
    #[doc(hidden)]
    pub fn matmul_e2(
        &self,
        batch: &mut B::Batch,
        w: &PlainWeight<B>,
        x: &View<B>,
        rows: u32,
        y: &View<B>,
    ) -> Result<()> {
        let (xe, ye) = self.matmul_checks(w, x, rows, y)?;
        let gx = count("matmul outputs", u64::from(w.out_features) * 32)?;
        let p = self.pipe(
            &MATMUL_E2,
            &[
                ("OutT", ty(ye)),
                ("IN", int(w.in_features)),
                ("OUT", int(w.out_features)),
                ("GROUPS", int(w.groups)),
            ],
            &[(w.w.elem, false), (xe, false)],
            &[ye],
        )?;
        self.launch(
            batch,
            &MATMUL_E2,
            &p,
            &[Arg::Buf(&w.w), Arg::Buf(x)],
            &[y],
            [gx, w.groups, rows],
            [256, 1, 1],
        )
    }
}
