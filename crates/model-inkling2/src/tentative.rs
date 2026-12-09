//! Tentative decode verification and commit with drafter taps.
//!
//! Wraps [`Model::step`] (1..=8 tentative decode rows) and [`Model::commit_with`] so a speculative
//! round can:
//! 1. Forward `[root, d_1..=d_m]` as tentative rows while capturing taps into a reusable [`TapBufs`].
//! 2. Inspect logits rows `0..=m` one at a time during the walk without copying them.
//! 3. Commit the accepted prefix `keep` (`0..=rows`), pack rows `0..keep` of the captured taps to
//!    BF16, and append them to the slot's [`dflash::GpuRing`] in **one** command buffer.

use dflash::{BatchRingAppend, GpuDrafter, GpuRing};
use gpu_rt::{Backend, BufKind, Elem, View};
use model_common::{ModelError, Result};

use crate::model::{BatchSlotIn, Input, Logits, Model, ReadoutOpts, Taps};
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

/// One slot's inputs to [`VerifyStep::commit_paths_with_rings_batch_async`].
pub struct BatchCommitRingIn<'a, B: Backend> {
    pub step: VerifyStep<B>,
    pub slot: &'a mut Slot<B>,
    /// Accepted topological row indices (`0..keep` for a contiguous chain, `&[]` for `keep == 0`,
    /// or a non-contiguous accepted tree path `path[d] >= d`).
    pub path: &'a [u32],
    /// Optional `(drafter, ring, tap_bufs)` to pack accepted taps and append to the slot's ring
    /// in the same command buffer (omitted when `keep == 0` or no GPU ring is attached).
    pub ring: Option<(&'a GpuDrafter<B>, &'a mut GpuRing<B>, &'a TapBufs<B>)>,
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
        Self::begin_tree_with_readout(
            model,
            slot,
            ids,
            None,
            tap_ids,
            tap_bufs,
            ReadoutOpts::f32_softcap(),
        )
    }

    /// Like [`Self::begin`] with explicit [`ReadoutOpts`].
    pub fn begin_with_readout(
        model: &Model<B>,
        slot: &mut Slot<B>,
        ids: &[u32],
        tap_ids: Option<&[u32]>,
        tap_bufs: Option<&TapBufs<B>>,
        readout: ReadoutOpts,
    ) -> Result<Self> {
        Self::begin_tree_with_readout(model, slot, ids, None, tap_ids, tap_bufs, readout)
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
        Self::begin_tree_with_readout(
            model,
            slot,
            ids,
            tree,
            tap_ids,
            tap_bufs,
            ReadoutOpts::f32_softcap(),
        )
    }

    /// Like [`Self::begin_tree`] with explicit [`ReadoutOpts`].
    pub fn begin_tree_with_readout(
        model: &Model<B>,
        slot: &mut Slot<B>,
        ids: &[u32],
        tree: Option<&VerifyTree>,
        tap_ids: Option<&[u32]>,
        tap_bufs: Option<&TapBufs<B>>,
        readout: ReadoutOpts,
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
        let out = model.step_tree_with_readout(
            slot,
            &Input::text(ids),
            tree,
            taps_arg.as_ref(),
            readout,
        )?;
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
        Self::begin_trees_pair_with_readout(
            model,
            slot_a,
            ids_a,
            tree_a,
            tap_ids_a,
            tap_bufs_a,
            slot_b,
            ids_b,
            tree_b,
            tap_ids_b,
            tap_bufs_b,
            ReadoutOpts::f32_softcap(),
        )
    }

    /// Like [`Self::begin_trees_pair`] with explicit [`ReadoutOpts`].
    #[allow(clippy::too_many_arguments)]
    pub fn begin_trees_pair_with_readout(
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
        readout: ReadoutOpts,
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
        let mut steps = Self::begin_trees_batch_with_readout(model, &mut items, readout)?;
        let sb = steps.pop().expect("2 steps");
        let sa = steps.pop().expect("2 steps");
        Ok((sa, sb))
    }

    /// Run a batched tentative decode step across `N >= 1` slots (`Σ ids.len() <= 64` rows),
    /// returning independent [`VerifyStep`] handles for all slots from a single target GPU forward.
    pub fn begin_trees_batch(
        model: &Model<B>,
        items: &mut [BatchVerifyIn<'_, B>],
    ) -> Result<Vec<Self>> {
        Self::begin_trees_batch_with_readout(model, items, ReadoutOpts::f32_softcap())
    }

    /// Like [`Self::begin_trees_batch`] with explicit [`ReadoutOpts`].
    pub fn begin_trees_batch_with_readout(
        model: &Model<B>,
        items: &mut [BatchVerifyIn<'_, B>],
        readout: ReadoutOpts,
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

        let outs = model.step_trees_batch_with_readout(&mut model_in, readout)?;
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

    /// Async batched commit across `N` slots in **one** GPU command buffer: commits every slot's
    /// store (`commit` or `commit_path`), packs accepted taps for every slot with `keep > 0` and
    /// captured taps, and appends to all active rings via **one** [`GpuDrafter::append_batch`]
    /// (whenever all active slots share the same drafter).
    ///
    /// Returns `Ok(None)` when `items` is empty, otherwise `Ok(Some(ticket))`.
    pub fn commit_paths_with_rings_batch_async<'a, I>(
        model: &Model<B>,
        items: I,
    ) -> Result<Option<B::Ticket>>
    where
        I: IntoIterator<Item = BatchCommitRingIn<'a, B>>,
    {
        let mut items: Vec<BatchCommitRingIn<'a, B>> = items.into_iter().collect();
        if items.is_empty() {
            return Ok(None);
        }
        let n = items.len();
        let mut commit_paths: Vec<(&mut Slot<B>, &[u32])> = Vec::with_capacity(n);
        #[allow(clippy::type_complexity)]
        let mut ring_meta: Vec<(
            &VerifyStep<B>,
            &[u32],
            Option<(&'a GpuDrafter<B>, &mut GpuRing<B>, &'a TapBufs<B>)>,
        )> = Vec::with_capacity(n);

        for it in items.iter_mut() {
            commit_paths.push((it.slot, it.path));
            let ring_opt = it.ring.as_mut().map(|(d, r, t)| (*d, &mut **r, *t));
            ring_meta.push((&it.step, it.path, ring_opt));
        }

        model.commit_paths_batch_with_async(&mut commit_paths, |batch, path_views| {
            let mut packed_views: Vec<Option<View<B>>> = Vec::with_capacity(n);
            let mut shared_drafter: Option<&'a GpuDrafter<B>> = None;
            let mut all_same_drafter = true;
            let mut active_rings = 0usize;

            for ((step, path, ring_opt), pv_opt) in ring_meta.iter().zip(path_views.iter()) {
                let keep = path.len() as u32;
                if keep > 0
                    && let Some(raw) = step.taps_raw.as_ref()
                    && let Some((drafter, _, tap_bufs)) = ring_opt.as_ref()
                {
                    let packed = tap_bufs.packed_for(keep);
                    match pv_opt {
                        None => {
                            pack_taps(
                                &model.kit,
                                batch,
                                raw,
                                step.num_taps,
                                step.rows,
                                0,
                                keep,
                                step.hidden,
                                &packed,
                            )?;
                        }
                        Some(path_view) => {
                            pack_taps_path(
                                &model.kit,
                                batch,
                                raw,
                                path_view,
                                step.num_taps,
                                step.rows,
                                keep,
                                step.hidden,
                                &packed,
                            )?;
                        }
                    }
                    packed_views.push(Some(packed));
                    active_rings += 1;
                    match shared_drafter {
                        None => shared_drafter = Some(*drafter),
                        Some(first) => {
                            if !std::ptr::eq(first, *drafter) {
                                all_same_drafter = false;
                            }
                        }
                    }
                } else {
                    packed_views.push(None);
                }
            }

            if active_rings > 0 {
                if all_same_drafter && let Some(drafter) = shared_drafter {
                    let mut appends: Vec<BatchRingAppend<'_, B>> = Vec::with_capacity(active_rings);
                    for ((step, path, ring_opt), packed_opt) in
                        ring_meta.iter_mut().zip(packed_views.iter())
                    {
                        if let (Some((_, ring, _)), Some(packed)) =
                            (ring_opt.as_mut(), packed_opt.as_ref())
                        {
                            appends.push(BatchRingAppend {
                                ring,
                                taps: packed,
                                n: path.len(),
                                pos: u64::from(step.pos0),
                            });
                        }
                    }
                    drafter.append_batch(batch, &mut appends)?;
                } else {
                    for ((step, path, ring_opt), packed_opt) in
                        ring_meta.iter_mut().zip(packed_views.iter())
                    {
                        if let (Some((drafter, ring, _)), Some(packed)) =
                            (ring_opt.as_mut(), packed_opt.as_ref())
                        {
                            drafter.append(
                                batch,
                                ring,
                                packed,
                                path.len(),
                                u64::from(step.pos0),
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })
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

#[cfg(all(test, target_os = "macos"))]
mod batch_commit_tests {
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::Arc;

    use dflash::config::{Pin, admit_config};
    use dflash::testkit::tiny::{config_json, random_tensors};
    use dflash::{DeviceWeights, DrafterWeightDtype, GpuDrafter, GpuRing, Kit as DfKit};
    use gpu_rt::{Backend, Elem, MetalBackend, ScratchPool, View, metal};
    use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
    use model_common::source::PlainTensor;
    use model_common::{Cx, WeightSource};
    use ops::Ops;
    use safetensors_mmap::Shard;

    use super::*;
    use crate::model::ModelOpts;
    use crate::taps::target_facts;
    use crate::twin::TextConfig;

    #[derive(Default)]
    struct FixtureSource {
        plains: HashMap<String, PlainTensor>,
    }

    impl WeightSource for FixtureSource {
        fn plain(&self, name: &str) -> Option<PlainTensor> {
            self.plains.get(name).cloned()
        }
    }

    fn load_tiny_model(kv: Elem) -> (Arc<MetalBackend>, Model<MetalBackend>) {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inkling2");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("inkling2_tiny.json")).unwrap())
                .unwrap();
        let cfg = TextConfig::from_json(&meta["config"]["text_config"]).unwrap();
        let sh = Shard::open(&dir.join("inkling2_tiny_weights.safetensors")).unwrap();
        let mut src = FixtureSource::default();
        for t in sh.tensors() {
            src.plains.insert(
                t.name.clone(),
                PlainTensor {
                    dtype: t.dtype.expect("known dtype"),
                    shape: t.shape.clone(),
                    bytes: sh.bytes(t).to_vec(),
                },
            );
        }
        let b = Arc::new(metal().expect("Metal device"));
        let pool = ScratchPool::default();
        let ops = Arc::new(Ops::new(Arc::clone(&b), pool.clone()).unwrap());
        let hrnax = Arc::new(
            HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool).unwrap(),
        );
        let cx = Cx::new(ops).with_hrnax(hrnax);
        let model = Model::load(
            cfg,
            &src,
            cx,
            ModelOpts {
                kv,
                ..ModelOpts::default()
            },
        )
        .unwrap();
        (b, model)
    }

    fn tiny_drafter_for(
        m: &Model<MetalBackend>,
        seed: u64,
        dtype: DrafterWeightDtype,
    ) -> GpuDrafter<MetalBackend> {
        let nv = m.visits.len() as u32;
        let tap_ids = vec![1, 5, 11, nv];
        let mask_id = (m.cfg.unpadded_vocab - 2) as u32;
        let facts = target_facts(&m.cfg, tap_ids, mask_id);
        let pin = Pin {
            name: "tiny-inkling-dflash2",
            num_layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            intermediate: 96,
            sliding_window: 32,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            block_size: 8,
            conv_group: 16,
            selector_rank: 8,
            selector_top_k: 4,
        };
        let cfg_bytes = serde_json::to_vec(&config_json(&pin, &facts)).unwrap();
        let cfg = admit_config(&cfg_bytes, &pin, &facts).unwrap();
        let bits: HashMap<String, Vec<u16>> = random_tensors(&cfg, seed)
            .into_iter()
            .map(|(n, _, b)| (n, b))
            .collect();
        let w = match dtype {
            DrafterWeightDtype::Bf16 => {
                DeviceWeights::from_bits(m.cx.backend().as_ref(), &cfg, |name| bits[name].clone())
            }
            DrafterWeightDtype::Int8 => {
                DeviceWeights::from_bits_i8(m.cx.backend().as_ref(), &cfg, |name| {
                    bits[name].clone()
                })
            }
        }
        .unwrap();
        GpuDrafter::new(DfKit::new(Arc::clone(&m.cx.ops)), cfg, w)
    }

    fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
        let mut out = vec![0u8; v.bytes() as usize];
        b.read(&v.buf, v.offset, &mut out).unwrap();
        out
    }

    fn assert_ring_eq(
        b: &MetalBackend,
        got: &GpuRing<MetalBackend>,
        want: &GpuRing<MetalBackend>,
        layers: usize,
        ctx: &str,
    ) {
        assert_eq!(
            (got.base(), got.len(), got.end()),
            (want.base(), want.len(), want.end()),
            "{ctx}: ring run mismatch"
        );
        for li in 0..layers {
            assert_eq!(
                read_bytes(b, &got.k(li)),
                read_bytes(b, &want.k(li)),
                "{ctx}: layer {li} ring.k mismatch"
            );
            assert_eq!(
                read_bytes(b, &got.v(li)),
                read_bytes(b, &want.v(li)),
                "{ctx}: layer {li} ring.v mismatch"
            );
        }
    }

    #[test]
    fn commit_paths_with_rings_batch_matches_solo_mixed_chain_tree_and_keep_zero() {
        for kv in [Elem::BF16, Elem::U8] {
            let (b, model) = load_tiny_model(kv);
            let vcap = model.cfg.unpadded_vocab as u32;
            let hidden = model.cfg.hidden as u32;

            for dtype in [DrafterWeightDtype::Bf16, DrafterWeightDtype::Int8] {
                let drafter = tiny_drafter_for(&model, 0xB15_0002, dtype);
                let tap_ids = drafter.cfg.tap_ids.clone();
                let n_taps = tap_ids.len() as u32;

                let prompts: [Vec<u32>; 4] = [
                    vec![1, 5, 9, 13],
                    vec![2, 6, 10, 14, 18, 22],
                    vec![3, 7, 11, 15, 19],
                    vec![4, 8, 12, 16, 20, 24, 28],
                ];
                let tree1 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 0, 3, 4]).unwrap();
                let tree3 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 0]).unwrap();
                let verify_ids: [Vec<u32>; 4] = [
                    vec![10, 11, 12, 13, 14],     // contiguous chain
                    vec![20, 21, 22, 23, 24, 25], // branching tree -> non-contiguous [0, 3, 4]
                    vec![30, 31, 32],             // keep = 0 error/discard slot
                    vec![40, 41, 42, 43, 44],     // branching tree -> non-contiguous [0, 4]
                ];
                let paths: [Vec<u32>; 4] = [vec![0, 1, 2], vec![0, 3, 4], vec![], vec![0, 4]];
                let next_toks: [u32; 4] = [7 % vcap, 19 % vcap, 29 % vcap, 37 % vcap];

                let mut solo_slots = Vec::new();
                let mut batch_slots = Vec::new();
                let mut solo_rings = Vec::new();
                let mut batch_rings = Vec::new();
                let mut solo_taps = Vec::new();
                let mut batch_taps = Vec::new();

                for prompt in &prompts {
                    let mut ss = model.new_slot(64).unwrap();
                    let mut bs = model.new_slot(64).unwrap();
                    let mut sr = drafter.new_ring().unwrap();
                    let mut br = drafter.new_ring().unwrap();
                    prefill_with_ring(
                        &model,
                        &mut ss,
                        &Input::text(prompt),
                        Logits::Last,
                        &drafter,
                        &mut sr,
                    )
                    .unwrap();
                    prefill_with_ring(
                        &model,
                        &mut bs,
                        &Input::text(prompt),
                        Logits::Last,
                        &drafter,
                        &mut br,
                    )
                    .unwrap();
                    solo_slots.push(ss);
                    batch_slots.push(bs);
                    solo_rings.push(sr);
                    batch_rings.push(br);
                    solo_taps.push(TapBufs::alloc(b.as_ref(), n_taps, hidden).unwrap());
                    batch_taps.push(TapBufs::alloc(b.as_ref(), n_taps, hidden).unwrap());
                }

                let trees: [Option<&VerifyTree>; 4] = [None, Some(&tree1), None, Some(&tree3)];

                // Run identical batched verify on both sets so inputs are identical.
                let solo_steps = {
                    let mut v_in: Vec<BatchVerifyIn<'_, MetalBackend>> = solo_slots
                        .iter_mut()
                        .enumerate()
                        .map(|(i, slot)| BatchVerifyIn {
                            slot,
                            ids: &verify_ids[i],
                            tree: trees[i],
                            tap_ids: Some(&tap_ids),
                            tap_bufs: Some(&solo_taps[i]),
                        })
                        .collect();
                    VerifyStep::begin_trees_batch(&model, &mut v_in).unwrap()
                };
                let batch_steps = {
                    let mut v_in: Vec<BatchVerifyIn<'_, MetalBackend>> = batch_slots
                        .iter_mut()
                        .enumerate()
                        .map(|(i, slot)| BatchVerifyIn {
                            slot,
                            ids: &verify_ids[i],
                            tree: trees[i],
                            tap_ids: Some(&tap_ids),
                            tap_bufs: Some(&batch_taps[i]),
                        })
                        .collect();
                    VerifyStep::begin_trees_batch(&model, &mut v_in).unwrap()
                };

                // Solo per-slot commits.
                for (i, step) in solo_steps.into_iter().enumerate() {
                    let tk = if paths[i].is_empty() {
                        step.commit_async(&model, &mut solo_slots[i], 0).unwrap()
                    } else {
                        step.commit_path_with_ring_async(
                            &model,
                            &mut solo_slots[i],
                            &paths[i],
                            &drafter,
                            &mut solo_rings[i],
                            &solo_taps[i],
                        )
                        .unwrap()
                    };
                    b.wait(tk).unwrap();
                }

                // ONE batched store commit + ONE drafter.append_batch across all 4 slots.
                let tk = {
                    let commit_items: Vec<BatchCommitRingIn<'_, MetalBackend>> = batch_steps
                        .into_iter()
                        .zip(batch_slots.iter_mut())
                        .zip(batch_rings.iter_mut())
                        .enumerate()
                        .map(|(i, ((step, slot), ring))| BatchCommitRingIn {
                            step,
                            slot,
                            path: &paths[i],
                            ring: (!paths[i].is_empty()).then_some((
                                &drafter,
                                ring,
                                &batch_taps[i],
                            )),
                        })
                        .collect();
                    VerifyStep::commit_paths_with_rings_batch_async(&model, commit_items)
                        .unwrap()
                        .expect("non-empty batch returns ticket")
                };
                b.wait(tk).unwrap();

                for i in 0..4 {
                    assert_eq!(
                        batch_slots[i].len(),
                        solo_slots[i].len(),
                        "kv={kv:?} dtype={dtype:?} slot={i}: len mismatch"
                    );
                    assert_ring_eq(
                        b.as_ref(),
                        &batch_rings[i],
                        &solo_rings[i],
                        drafter.cfg.num_layers,
                        &format!("kv={kv:?} dtype={dtype:?} slot={i}"),
                    );
                    let sl = model
                        .decode_with_argmax(&mut solo_slots[i], &[next_toks[i]])
                        .unwrap();
                    let bl = model
                        .decode_with_argmax(&mut batch_slots[i], &[next_toks[i]])
                        .unwrap();
                    assert_eq!(
                        bl.1, sl.1,
                        "kv={kv:?} dtype={dtype:?} slot={i}: post-commit argmax mismatch"
                    );
                    assert_eq!(
                        read_bytes(b.as_ref(), &bl.0),
                        read_bytes(b.as_ref(), &sl.0),
                        "kv={kv:?} dtype={dtype:?} slot={i}: post-commit logits must be 0-ULP"
                    );
                }
            }
        }
    }
}
