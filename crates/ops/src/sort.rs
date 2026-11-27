//! `sort_slots`: the prefill chain's slot sort on the GPU. Runs over
//! blocks of slots in three launches of one family (count, positions, place) instead of one threadgroup; a stable sort
//! has one answer, so the bytes are identical.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::ctx::{Kdef, Ops, check, count};
use crate::error::{OpsError, Result};

pub(crate) const SORT: Kdef = Kdef {
    name: "ops_sort_slots",
    header: "",
    body: include_str!("../msl/sort_slots.metal"),
    inputs: &["ids", "n", "experts"],
    outputs: &["sorted", "order", "counts"],
};

/// The most experts `sort_slots` counts (as the prefill chain's window table).
pub const SORT_MAX_EXPERTS: u32 = 512;

/// Slots per block of the block sort.
const SORT_BLOCK: u32 = 256;

impl<B: Backend> Ops<B> {
    /// A stable sort of `ids` (U32 `[n]`, each below `experts`) by id: `sorted` U32 `[n]`, `order` I32 `[n]` with
    /// `sorted[i] = ids[order[i]]`.
    pub fn sort_slots(
        &self,
        batch: &mut B::Batch,
        ids: &View<B>,
        experts: u32,
        sorted: &View<B>,
        order: &View<B>,
    ) -> Result<()> {
        if experts == 0 || experts > SORT_MAX_EXPERTS {
            return Err(OpsError::Shape(format!(
                "sort_slots: {experts} experts (at most {SORT_MAX_EXPERTS})"
            )));
        }
        let n = count("sort_slots", ids.len)?;
        check("ids", ids, Elem::U32, u64::from(n))?;
        check("sorted", sorted, Elem::U32, u64::from(n))?;
        check("order", order, Elem::I32, u64::from(n))?;
        let blocks = n.div_ceil(SORT_BLOCK);
        let counts = self.scratch(batch, Elem::U32, u64::from(blocks) * u64::from(experts + 1))?;
        let gx = count(
            "sort_slots blocks",
            u64::from(blocks) * u64::from(SORT_BLOCK),
        )?;
        for step in 0..3 {
            let p = self.pipe(
                &SORT,
                &[
                    ("STEP", TemplateValue::Int(step)),
                    ("BS", TemplateValue::Int(SORT_BLOCK as i32)),
                ],
                &[(Elem::U32, false), (Elem::U32, true), (Elem::U32, true)],
                &[Elem::U32, Elem::I32, Elem::U32],
            )?;
            let (grid, group) = if step == 1 {
                let g = self.b.max_group_threads(&p).min(1024);
                (g, g)
            } else {
                (gx, SORT_BLOCK)
            };
            self.launch(
                batch,
                &SORT,
                &p,
                &[Arg::Buf(ids), Arg::scalar_u32(n), Arg::scalar_u32(experts)],
                &[sorted, order, &counts],
                [grid, 1, 1],
                [group, 1, 1],
            )?;
        }
        Ok(())
    }
}
