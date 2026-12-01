//! Tentative decode verification and commit with drafter taps.
//!
//! Wraps [`Model::step`] (1..=8 tentative decode rows) and [`Model::commit_with`] so a speculative
//! round can:
//! 1. Forward `[root, d_1..=d_m]` as tentative rows while capturing taps into a reusable [`TapBufs`].
//! 2. Inspect logits rows `0..=m` one at a time during the walk without copying them.
//! 3. Commit the accepted prefix `keep` (`0..=rows`), pack rows `0..keep` of the captured taps to
//!    BF16, and append them to the slot's [`dflash::GpuRing`] in **one** command buffer.

use dflash::{GpuDrafter, GpuRing};
use gpu_rt::{Backend, BufKind, Elem, View};
use model_common::{ModelError, Result};

use crate::model::{BatchSlotIn, Input, Logits, Model, Taps};
use crate::state::{Slot, VocabTailStats};
use crate::taps::{TapBufs, pack_taps, pack_taps_path};
use crate::tree::VerifyTree;

/// One slot's inputs to [`VerifyStep::begin_trees_batch`].
pub struct BatchVerifyIn<'a, B: Backend> {
    pub slot: &'a mut Slot<B>,
    pub ids: &'a [u32],
    pub tree: Option<&'a VerifyTree>,
    pub tap_ids: Option<&'a [u32]>,
    pub tap_bufs: Option<&'a TapBufs<B>>,
}

/// An open tentative decode step (`1..=16` rows), holding its logits rows and optional captured taps.
pub struct VerifyStep<B: Backend> {
    logits: View<B>,
    argmax: Vec<u32>,
    topk: Vec<(u32, f32)>,
    topk_k: u32,
    topk_stats: Vec<VocabTailStats>,
    rows: u32,
    vocab: u32,
    pos0: u32,
    taps_raw: Option<View<B>>,
    num_taps: u32,
    hidden: u32,
}

impl<B: Backend> VerifyStep<B> {
    /// Run a tentative decode step of `ids` (`1..=8` rows). When `tap_ids` and `tap_bufs` are
    /// provided, captures those taps into `tap_bufs.raw_for(ids.len())` during the same forward.
    pub fn begin(
        model: &Model<B>,
        slot: &mut Slot<B>,
        ids: &[u32],
        tap_ids: Option<&[u32]>,
        tap_bufs: Option<&TapBufs<B>>,
    ) -> Result<Self> {
        Self::begin_tree(model, slot, ids, None, tap_ids, tap_bufs)
    }

    /// Run a tentative decode step over a `1..=16`-row [`VerifyTree`] (`None` for a linear chain).
    pub fn begin_tree(
        model: &Model<B>,
        slot: &mut Slot<B>,
        ids: &[u32],
        tree: Option<&VerifyTree>,
        tap_ids: Option<&[u32]>,
        tap_bufs: Option<&TapBufs<B>>,
    ) -> Result<Self> {
        let rows = ids.len() as u32;
        let pos0 = slot.len();
        let (taps_raw, num_taps) = match (tap_ids, tap_bufs) {
            (Some(tids), Some(bufs)) => (Some(bufs.raw_for(rows)), tids.len() as u32),
            _ => (None, 0),
        };
        let taps_arg = match (tap_ids, taps_raw.as_ref()) {
            (Some(tids), Some(raw)) => Some(Taps::new(tids, raw)),
            _ => None,
        };
        let out =
            model.step_tree_with_topk_stats(slot, &Input::text(ids), tree, taps_arg.as_ref())?;
        Ok(Self {
            logits: out.logits,
            argmax: out.argmax,
            topk: out.topk,
            topk_k: out.topk_k,
            topk_stats: out.stats,
            rows,
            vocab: model.cfg.unpadded_vocab as u32,
            pos0,
            taps_raw,
            num_taps,
            hidden: model.cfg.hidden as u32,
        })
    }

    /// Run a batched tentative decode step across **two** slots (`ids_a.len() + ids_b.len() <= 16` rows),
    /// delegating to [`Self::begin_trees_batch`] (Tier 2).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_trees_pair(
        model: &Model<B>,
        slot_a: &mut Slot<B>,
        ids_a: &[u32],
        tree_a: Option<&VerifyTree>,
        tap_ids_a: Option<&[u32]>,
        tap_bufs_a: Option<&TapBufs<B>>,
        slot_b: &mut Slot<B>,
        ids_b: &[u32],
        tree_b: Option<&VerifyTree>,
        tap_ids_b: Option<&[u32]>,
        tap_bufs_b: Option<&TapBufs<B>>,
    ) -> Result<(Self, Self)> {
        let mut items = [
            BatchVerifyIn {
                slot: slot_a,
                ids: ids_a,
                tree: tree_a,
                tap_ids: tap_ids_a,
                tap_bufs: tap_bufs_a,
            },
            BatchVerifyIn {
                slot: slot_b,
                ids: ids_b,
                tree: tree_b,
                tap_ids: tap_ids_b,
                tap_bufs: tap_bufs_b,
            },
        ];
        let mut steps = Self::begin_trees_batch(model, &mut items)?;
        let sb = steps.pop().expect("2 steps");
        let sa = steps.pop().expect("2 steps");
        Ok((sa, sb))
    }

    /// Run a batched tentative decode step across `N >= 1` slots (`Σ ids.len() <= 16` rows),
    /// returning independent [`VerifyStep`] handles for all slots from a single target GPU forward.
    pub fn begin_trees_batch(
        model: &Model<B>,
        items: &mut [BatchVerifyIn<'_, B>],
    ) -> Result<Vec<Self>> {
        let n = items.len();
        let mut rows_vec = Vec::with_capacity(n);
        let mut pos0_vec = Vec::with_capacity(n);
        let mut taps_raw_vec: Vec<Option<View<B>>> = Vec::with_capacity(n);
        let mut num_taps_vec = Vec::with_capacity(n);

        for it in items.iter() {
            let r = it.ids.len() as u32;
            rows_vec.push(r);
            pos0_vec.push(it.slot.len());
            let (raw, nt) = match (it.tap_ids, it.tap_bufs) {
                (Some(tids), Some(bufs)) => (Some(bufs.raw_for(r)), tids.len() as u32),
                _ => (None, 0),
            };
            taps_raw_vec.push(raw);
            num_taps_vec.push(nt);
        }

        let taps_args: Vec<Option<Taps<'_, B>>> = items
            .iter()
            .zip(taps_raw_vec.iter())
            .map(|(it, raw_opt)| match (it.tap_ids, raw_opt.as_ref()) {
                (Some(tids), Some(raw)) => Some(Taps::new(tids, raw)),
                _ => None,
            })
            .collect();

        let mut model_in: Vec<BatchSlotIn<'_, '_, B>> = items
            .iter_mut()
            .zip(taps_args.iter())
            .map(|(it, ta)| BatchSlotIn {
                slot: it.slot,
                ids: it.ids,
                tree: it.tree,
                taps: ta.as_ref(),
            })
            .collect();

        let outs = model.step_trees_batch_with_topk_stats(&mut model_in)?;
        let vocab = model.cfg.unpadded_vocab as u32;
        let hidden = model.cfg.hidden as u32;
        Ok(outs
            .into_iter()
            .enumerate()
            .zip(taps_raw_vec)
            .map(|((i, out), taps_raw)| Self {
                logits: out.logits,
                argmax: out.argmax,
                topk: out.topk,
                topk_k: out.topk_k,
                topk_stats: out.stats,
                rows: rows_vec[i],
                vocab,
                pos0: pos0_vec[i],
                taps_raw,
                num_taps: num_taps_vec[i],
                hidden,
            })
            .collect())
    }

    /// Precomputed GPU argmax of row `idx` (`0..rows`), computed in the same command buffer as the verify forward.
    pub fn argmax(&self, idx: u32) -> Option<u32> {
        self.argmax.get(idx as usize).copied()
    }

    /// Precomputed GPU top-k `(id, logit)` pairs of row `idx` (`0..rows`), ordered descending by logit.
    pub fn topk(&self, idx: u32) -> Option<&[(u32, f32)]> {
        let k = self.topk_k as usize;
        if k == 0 || idx >= self.rows {
            return None;
        }
        let start = (idx as usize) * k;
        self.topk.get(start..start + k)
    }

    /// Precomputed GPU full-vocab tail stats of row `idx` (`0..rows`), paired with [`Self::topk`].
    pub fn topk_stats(&self, idx: u32) -> Option<VocabTailStats> {
        self.topk_stats.get(idx as usize).copied()
    }

    /// Number of tentative rows in this step (`1..=8`).
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Context position of row 0 (the root).
    pub fn pos0(&self) -> u32 {
        self.pos0
    }

    /// F32 logits view `[unpadded_vocab]` for row `idx` (`0..rows`).
    pub fn row(&self, idx: u32) -> View<B> {
        assert!(idx < self.rows, "verify row {idx} >= {}", self.rows);
        self.logits.slice(
            u64::from(idx) * u64::from(self.vocab),
            u64::from(self.vocab),
        )
    }

    /// Full F32 logits view `[rows][unpadded_vocab]`.
    pub fn logits(&self) -> &View<B> {
        &self.logits
    }

    /// Commit `keep` (`0..=rows`) rows to `slot` without updating any drafter ring.
    pub fn commit(self, model: &Model<B>, slot: &mut Slot<B>, keep: u32) -> Result<()> {
        model.commit(slot, keep)
    }

    /// Async [`Self::commit`]: submits the store commit and returns its [`Backend::Ticket`] without waiting (T21).
    pub fn commit_async(
        self,
        model: &Model<B>,
        slot: &mut Slot<B>,
        keep: u32,
    ) -> Result<B::Ticket> {
        model.commit_with_async(slot, keep, |_| Ok(()))
    }

    /// Commit `keep` (`0..=rows`) rows to `slot`; when `keep > 0` and taps were captured, pack
    /// rows `0..keep` into `tap_bufs.packed_for(keep)` and append them to `ring` inside the same
    /// Metal command buffer.
    pub fn commit_with_ring(
        self,
        model: &Model<B>,
        slot: &mut Slot<B>,
        keep: u32,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &TapBufs<B>,
    ) -> Result<()> {
        let ticket = self.commit_with_ring_async(model, slot, keep, drafter, ring, tap_bufs)?;
        if let Err(e) = model.cx.backend().wait(ticket) {
            slot.failed = true;
            return Err(e.into());
        }
        Ok(())
    }

    /// Async [`Self::commit_with_ring`]: submits store commit + tap pack + ring append without blocking CPU (T21).
    pub fn commit_with_ring_async(
        self,
        model: &Model<B>,
        slot: &mut Slot<B>,
        keep: u32,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &TapBufs<B>,
    ) -> Result<B::Ticket> {
        let VerifyStep {
            rows,
            pos0,
            taps_raw,
            num_taps,
            hidden,
            ..
        } = self;
        model.commit_with_async(slot, keep, |batch| {
            if keep > 0
                && let Some(raw) = &taps_raw
            {
                let packed = tap_bufs.packed_for(keep);
                pack_taps(
                    &model.kit, batch, raw, num_taps, rows, 0, keep, hidden, &packed,
                )?;
                drafter.append(batch, ring, &packed, keep as usize, u64::from(pos0))?;
            }
            Ok(())
        })
    }

    /// Async commit of a topological accepted tree `path` (compacting K/V when non-contiguous, advancing conv tails
    /// along `path`, packing accepted rows' taps, and appending to `ring` in one command buffer, T21 F4).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_path_with_ring_async(
        self,
        model: &Model<B>,
        slot: &mut Slot<B>,
        path: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &TapBufs<B>,
    ) -> Result<B::Ticket> {
        let keep = path.len() as u32;
        if path.iter().enumerate().all(|(d, &r)| r == d as u32) {
            return self.commit_with_ring_async(model, slot, keep, drafter, ring, tap_bufs);
        }
        let VerifyStep {
            rows,
            pos0,
            taps_raw,
            num_taps,
            hidden,
            ..
        } = self;
        model.commit_path_with_async(slot, path, |batch, path_view| {
            if keep > 0
                && let Some(raw) = &taps_raw
            {
                let packed = tap_bufs.packed_for(keep);
                pack_taps_path(
                    &model.kit, batch, raw, path_view, num_taps, rows, keep, hidden, &packed,
                )?;
                drafter.append(batch, ring, &packed, keep as usize, u64::from(pos0))?;
            }
            Ok(())
        })
    }

    /// Async commit of an accepted tree `path` without updating any drafter ring.
    pub fn commit_path_async(
        self,
        model: &Model<B>,
        slot: &mut Slot<B>,
        path: &[u32],
    ) -> Result<B::Ticket> {
        let keep = path.len() as u32;
        if path.iter().enumerate().all(|(d, &r)| r == d as u32) {
            return self.commit_async(model, slot, keep);
        }
        model.commit_path_with_async(slot, path, |_, _| Ok(()))
    }
}

/// Prefill one chunk (`Input`) while capturing taps for its last `min(rows, ring.cap())` positions,
/// packing them to BF16, and appending them to `ring`.
///
/// Only the last `ring.cap()` rows (2,047 for Inkling) are packed and encoded into the drafter ring
/// (§9.3). Turning this on changes no byte of the target's logits or store.
pub fn prefill_with_ring<B: Backend>(
    model: &Model<B>,
    slot: &mut Slot<B>,
    input: &Input<'_, B>,
    logits: Logits,
    drafter: &GpuDrafter<B>,
    ring: &mut GpuRing<B>,
) -> Result<Option<View<B>>> {
    let cap = ring.cap();
    prefill_with_ring_keep(model, slot, input, logits, drafter, ring, cap)
}

/// [`prefill_with_ring`] capturing only the last `min(rows, ring.cap(), max_keep)` rows' taps.
/// When `keep == 0`, skips tap capture and ring append completely.
pub fn prefill_with_ring_keep<B: Backend>(
    model: &Model<B>,
    slot: &mut Slot<B>,
    input: &Input<'_, B>,
    logits: Logits,
    drafter: &GpuDrafter<B>,
    ring: &mut GpuRing<B>,
    max_keep: usize,
) -> Result<Option<View<B>>> {
    let n = input.ids.len() as u32;
    let keep = (n as usize).min(ring.cap()).min(max_keep) as u32;
    if keep == 0 {
        return model.prefill(slot, input, logits, None);
    }

    let pos0 = slot.len();
    let num_taps = drafter.cfg.tap_ids.len() as u32;
    let hidden = model.cfg.hidden as u32;
    let b = model.cx.backend();

    let raw_len = u64::from(num_taps) * u64::from(keep) * u64::from(hidden);
    let raw = View::new(
        b.alloc((raw_len * 4).max(4), BufKind::Scratch)?,
        Elem::F32,
        raw_len,
    );
    let taps = Taps::tail(&drafter.cfg.tap_ids, &raw, keep);
    let out = model.prefill(slot, input, logits, Some(&taps))?;

    let start = n - keep;
    let packed_len = u64::from(keep) * u64::from(num_taps) * u64::from(hidden);
    let packed = View::new(
        b.alloc((packed_len * 2).max(4), BufKind::Scratch)?,
        Elem::BF16,
        packed_len,
    );
    let mut batch = b.begin();
    pack_taps(
        &model.kit, &mut batch, &raw, num_taps, keep, 0, keep, hidden, &packed,
    )
    .map_err(ModelError::from)?;
    drafter
        .append(
            &mut batch,
            ring,
            &packed,
            keep as usize,
            u64::from(pos0 + start),
        )
        .map_err(ModelError::from)?;
    b.wait(b.commit(batch))?;
    Ok(out)
}
