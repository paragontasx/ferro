//! `gather_rows`: embedding rows into the residual streams.

use gpu_rt::{Arg, Backend, Elem, View};

use crate::ctx::{Kdef, Ops, as_bits, check, count};
use crate::error::{OpsError, Result};

pub(crate) const GATHER: Kdef = Kdef {
    name: "ops_gather_rows",
    header: "",
    body: include_str!("../msl/gather_rows.metal"),
    inputs: &["table", "ids", "rows", "width", "repeat", "count"],
    outputs: &["out"],
};

impl<B: Backend> Ops<B> {
    /// `out[i][r][:] = table[ids[i]][:]` for `r < repeat`: `table` `[rows][width]` (any type), `ids` U32 `[n]`, `out`
    /// `[n][repeat][width]` of the table's type. A bit copy; an id at or past `rows` writes a zero row.
    pub fn gather_rows(
        &self,
        batch: &mut B::Batch,
        table: &View<B>,
        width: u32,
        ids: &View<B>,
        repeat: u32,
        out: &View<B>,
    ) -> Result<()> {
        if width == 0
            || repeat == 0
            || !table.len.is_multiple_of(u64::from(width))
            || table.len == 0
        {
            return Err(OpsError::Shape(format!(
                "gather_rows: table of {} elements, width {width}, repeat {repeat}",
                table.len
            )));
        }
        let rows = count("gather_rows table rows", table.len / u64::from(width))?;
        check("ids", ids, Elem::U32, ids.len)?;
        let n = count(
            "gather_rows",
            ids.len * u64::from(repeat) * u64::from(width),
        )?;
        check("out", out, table.elem, u64::from(n))?;
        let (tb, ob) = (as_bits(table), as_bits(out));
        let p = self.pipe(
            &GATHER,
            &[],
            &[
                (tb.elem, false),
                (Elem::U32, false),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
                (Elem::U32, true),
            ],
            &[ob.elem],
        )?;
        self.launch(
            batch,
            &GATHER,
            &p,
            &[
                Arg::Buf(&tb),
                Arg::Buf(ids),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(width),
                Arg::scalar_u32(repeat),
                Arg::scalar_u32(n),
            ],
            &[&ob],
            [n, 1, 1],
            [256, 1, 1],
        )
    }
}
