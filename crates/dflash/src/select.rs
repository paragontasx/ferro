//! Readout and selection on the GPU (notes §4.6–4.8): the target's head over the block's rows `1..=m`, limited to its
//! `valid_vocab`; the top k per row (ids and logits); the selector's hidden projection; the lattice edges from the two
//! codebooks. The host then applies the soft cap where the target says and walks the best path ([`crate::path`]).
//! A whole round is one batch ([`GpuDrafter::draft`]).

use std::time::Instant;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, View};

use crate::ctx::GpuRing;
use crate::forward::GpuDrafter;
use crate::kernels::{self, Result};
use crate::path;
use crate::target::{DraftTargetGpu, Softcap};
use crate::twin::select::{Chain, Readout};

/// Raw host-side candidate lattice from one DFlash2 round (`m` draft slots, `k` candidates per slot).
///
/// For slot `s = 0`, every predecessor row in `edges[0][p][c]` is computed from the anchor (`root`).
/// For slot `s >= 1`, predecessor row `p` (`0..k`) corresponds to `cand[(s - 1) * k + p]`.
#[derive(Clone, Debug)]
pub struct DraftLattice {
    pub m: usize,
    pub k: usize,
    /// `[m][k]` candidate token ids, descending by unary logit.
    pub cand: Vec<u32>,
    /// `[m][k]` uncapped head logits (FP32).
    pub unary: Vec<f32>,
    /// `[m][k][k]` conditional edge scores (FP32).
    pub edges: Vec<f32>,
    /// Target logit softcap rule, if any.
    pub softcap: Option<Softcap>,
}

impl DraftLattice {
    /// Walk the single highest-scoring chain through this lattice (identical to [`path::walk`]).
    pub fn best_chain(&self) -> Chain {
        let readout = Readout {
            m: self.m,
            k: self.k,
            cand: self.cand.clone(),
            unary: self.unary.clone(),
            hp: Vec::new(),
        };
        path::walk(&readout, &self.edges, self.softcap)
    }
}

/// The device side of one round's readout: buffers the caller owns (not scratch, so they can be read after the
/// batch has run).
pub struct ReadoutBufs<B: Backend> {
    pub m: usize,
    pub k: usize,
    /// U32 `[m][k]`.
    pub cand: View<B>,
    /// FP32 `[m][k]`: the candidates' head logits, uncapped.
    pub unary: View<B>,
    /// BF16 `[m][rank]`.
    pub hp: View<B>,
    /// FP32 `[m][k][k]`: edge of (slot, predecessor row, candidate).
    pub edges: View<B>,
}

impl<B: Backend> ReadoutBufs<B> {
    /// Fresh buffers for `m` slots of `cfg`'s readout.
    pub fn alloc(b: &B, cfg: &crate::config::DrafterConfig, m: usize) -> Result<Self> {
        let k = cfg.selector_top_k;
        let mk = |elem: Elem, len: usize| -> Result<View<B>> {
            let buf = b.alloc((len * elem.size()) as u64, BufKind::Scratch)?;
            Ok(View::new(buf, elem, len as u64))
        };
        Ok(ReadoutBufs {
            m,
            k,
            cand: mk(Elem::U32, m * k)?,
            unary: mk(Elem::F32, m * k)?,
            hp: mk(Elem::BF16, m * cfg.selector_rank)?,
            edges: mk(Elem::F32, m * k * k)?,
        })
    }
}

/// Reusable device buffers for one slot's speculative draft rounds (up to `block_size - 1` draft
/// slots), avoiding per-round Metal buffer allocations.
pub struct DraftBufs<B: Backend> {
    pub max_m: usize,
    pub k: usize,
    pub hidden_dim: usize,
    pub rank: usize,
    /// BF16 `[block_size][hidden]`.
    pub hidden: View<B>,
    /// U32 `[max_m][k]`.
    pub cand: View<B>,
    /// FP32 `[max_m][k]`.
    pub unary: View<B>,
    /// BF16 `[max_m][rank]`.
    pub hp: View<B>,
    /// FP32 `[max_m][k][k]`.
    pub edges: View<B>,
}

impl<B: Backend> DraftBufs<B> {
    pub fn alloc(b: &B, cfg: &crate::config::DrafterConfig) -> Result<Self> {
        let max_m = cfg.block_size.saturating_sub(1).max(1);
        let k = cfg.selector_top_k;
        let hidden_dim = cfg.hidden;
        let rank = cfg.selector_rank;
        let mk = |elem: Elem, len: usize| -> Result<View<B>> {
            let buf = b.alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)?;
            Ok(View::new(buf, elem, len as u64))
        };
        Ok(Self {
            max_m,
            k,
            hidden_dim,
            rank,
            hidden: mk(Elem::BF16, (max_m + 1) * hidden_dim)?,
            cand: mk(Elem::U32, max_m * k)?,
            unary: mk(Elem::F32, max_m * k)?,
            hp: mk(Elem::BF16, max_m * rank)?,
            edges: mk(Elem::F32, max_m * k * k)?,
        })
    }

    pub fn readout_for(&self, m: usize) -> ReadoutBufs<B> {
        assert!(
            m > 0 && m <= self.max_m,
            "draft m={m} > max_m={}",
            self.max_m
        );
        ReadoutBufs {
            m,
            k: self.k,
            cand: self.cand.slice(0, (m * self.k) as u64),
            unary: self.unary.slice(0, (m * self.k) as u64),
            hp: self.hp.slice(0, (m * self.rank) as u64),
            edges: self.edges.slice(0, (m * self.k * self.k) as u64),
        }
    }

    pub fn hidden_for(&self, out_rows: usize) -> View<B> {
        self.hidden.slice(0, (out_rows * self.hidden_dim) as u64)
    }
}

/// One slot's inputs to [`GpuDrafter::draft_lattices_pair_into_after`] (Tier 2).
pub struct PairDraftIn<'a, B: Backend> {
    pub ring: &'a GpuRing<B>,
    pub bufs: &'a DraftBufs<B>,
    pub root: u32,
    pub anchor: u64,
    pub m: usize,
    pub prev: Option<B::Ticket>,
}

/// Everything one GPU round computed, read back.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuDraft {
    /// Final-normed hidden rows `0..=m`, `[m + 1][hidden]` (BF16 values).
    pub hidden: Vec<f32>,
    pub readout: Readout,
    /// `[m][k][k]` edges (FP32).
    pub edges: Vec<f32>,
    pub chain: Chain,
    /// GPU seconds of the round's batch.
    pub gpu_seconds: f64,
    /// Wall seconds from encode to the chain.
    pub wall_seconds: f64,
}

struct HeadOut<'a, B: Backend> {
    logits: View<B>,
    stride: usize,
    scan_n: usize,
    hot_ids: Option<&'a View<B>>,
}

impl<B: Backend> GpuDrafter<B> {
    /// Run either the hot-vocab quantized draft head (with index remapping back to original
    /// `vocab_id`s) or the full target head.
    fn eval_readout_head<'a>(
        &'a self,
        batch: &mut B::Batch,
        target: &'a dyn DraftTargetGpu<B>,
        rows: &View<B>,
        n_rows: usize,
        valid: usize,
        target_stride: usize,
    ) -> Result<HeadOut<'a, B>> {
        let kit = &self.kit;
        if let (Some(hot_n), Some(hot_ids)) = (target.hot_vocab_len(), target.hot_vocab_ids()) {
            if hot_n == 0
                || hot_n > valid
                || hot_ids.elem != Elem::U32
                || hot_ids.len != hot_n as u64
            {
                return Err(ops::OpsError::Shape(format!(
                    "readout: invalid target hot_vocab_len={hot_n} (valid={valid}, ids={:?}×{})",
                    hot_ids.elem, hot_ids.len
                )));
            }
            let logits = kit.scratch(batch, Elem::F32, (n_rows * hot_n) as u64)?;
            target.head_hot_gpu(&kit.ops, batch, rows, n_rows as u32, &logits)?;
            return Ok(HeadOut {
                logits,
                stride: hot_n,
                scan_n: hot_n,
                hot_ids: Some(hot_ids),
            });
        }
        if let Some(hh) = &self.hot_head {
            let hot_n = hh.hot_vocab_len();
            let hot_ids = hh.hot_vocab_ids();
            if hot_n == 0
                || hot_n > valid
                || hot_ids.elem != Elem::U32
                || hot_ids.len != hot_n as u64
            {
                return Err(ops::OpsError::Shape(format!(
                    "readout: invalid drafter hot_vocab_len={hot_n} (valid={valid}, ids={:?}×{})",
                    hot_ids.elem, hot_ids.len
                )));
            }
            let logits = kit.scratch(batch, Elem::F32, (n_rows * hot_n) as u64)?;
            hh.head_hot_gpu(kit, batch, rows, n_rows as u32, &logits)?;
            return Ok(HeadOut {
                logits,
                stride: hot_n,
                scan_n: hot_n,
                hot_ids: Some(hot_ids),
            });
        }
        let logits = kit.scratch(batch, Elem::F32, (n_rows * target_stride) as u64)?;
        target.head_gpu_strided(&kit.ops, batch, rows, n_rows as u32, &logits)?;
        Ok(HeadOut {
            logits,
            stride: target_stride,
            scan_n: valid,
            hot_ids: None,
        })
    }

    fn topk_and_remap_rows(
        &self,
        batch: &mut B::Batch,
        head: &HeadOut<'_, B>,
        m: usize,
        k: usize,
        cand_out: &View<B>,
        unary_out: &View<B>,
    ) -> Result<()> {
        let kit = &self.kit;
        match head.hot_ids {
            Some(hids) => {
                let cand_local = kit.scratch(batch, Elem::U32, (m * k) as u64)?;
                kernels::top_vocab_strided(
                    kit,
                    batch,
                    &head.logits,
                    m as u32,
                    head.stride as u32,
                    head.scan_n as u32,
                    k as u32,
                    &cand_local,
                    unary_out,
                )?;
                kernels::remap_ids(
                    kit,
                    batch,
                    &cand_local,
                    hids,
                    (m * k) as u32,
                    head.scan_n as u32,
                    cand_out,
                )
            }
            None => kernels::top_vocab_strided(
                kit,
                batch,
                &head.logits,
                m as u32,
                head.stride as u32,
                head.scan_n as u32,
                k as u32,
                cand_out,
                unary_out,
            ),
        }
    }

    /// The readout of slots `0..out.m` in `batch` into `out`: `hidden` BF16 `[≥ m + 1][hidden]` (row 0, the anchor, is
    /// not read out); `anchor_id` is the root, slot 0's predecessor.
    pub fn readout(
        &self,
        batch: &mut B::Batch,
        target: &dyn DraftTargetGpu<B>,
        hidden: &View<B>,
        anchor_id: u32,
        out: &ReadoutBufs<B>,
    ) -> Result<()> {
        let m = out.m;
        let cfg = &self.cfg;
        let kit = &self.kit;
        let h = cfg.hidden;
        if m == 0 || ((m + 1) * h) as u64 > hidden.len {
            return Err(ops::OpsError::Shape(format!("readout of {m} slots")));
        }
        let facts = target.facts();
        if facts.hidden != h || facts.valid_vocab > cfg.vocab_size {
            return Err(ops::OpsError::Shape(
                "readout: the target's facts differ".into(),
            ));
        }
        let valid = facts.valid_vocab;
        let stride = target.head_stride();
        if stride < valid {
            return Err(ops::OpsError::Shape(format!(
                "readout: head_stride {stride} < valid_vocab {valid}"
            )));
        }
        let k = cfg.selector_top_k;
        let rank = cfg.selector_rank;
        let rows = hidden.slice(h as u64, (m * h) as u64);
        if out.k != k {
            return Err(ops::OpsError::Shape(format!(
                "readout buffers of k {}",
                out.k
            )));
        }
        let head = self.eval_readout_head(batch, target, &rows, m, valid, stride)?;
        self.topk_and_remap_rows(batch, &head, m, k, &out.cand, &out.unary)?;
        let ReadoutBufs {
            cand, hp, edges, ..
        } = out;
        kit.ops
            .matmul(batch, &self.w.hidden_projection, &rows, m as u32, hp)?;
        kernels::edges(
            kit,
            batch,
            cand,
            hp,
            m as u32,
            k as u32,
            rank as u32,
            anchor_id,
            &self.w.pred_cb,
            &self.w.succ_cb,
            edges,
        )
    }

    /// Batched 2-slot readout in `batch`: shares one `target.head_gpu_strided` (`347 MB` K6 `lm_head`) and one
    /// Batched 2-slot [`Self::readout`]: delegates to [`Self::readout_batch`] (0-ULP bit-exact per
    /// slot, Tier 2).
    #[allow(clippy::too_many_arguments)]
    pub fn readout_pair(
        &self,
        batch: &mut B::Batch,
        target: &dyn DraftTargetGpu<B>,
        hidden_a: &View<B>,
        anchor_id_a: u32,
        out_a: &ReadoutBufs<B>,
        hidden_b: &View<B>,
        anchor_id_b: u32,
        out_b: &ReadoutBufs<B>,
    ) -> Result<()> {
        self.readout_batch(
            batch,
            target,
            &[
                (hidden_a, anchor_id_a, out_a),
                (hidden_b, anchor_id_b, out_b),
            ],
        )
    }

    /// Batched N-slot [`Self::readout`]: executes **one** target `lm_head` launch, **one**
    /// `hidden_projection` launch, and **one** `top_vocab_strided` (+ `remap_ids`) launch across
    /// `Σ out_i.m` rows while writing each slot's `cand`, `unary`, `hp`, and `edges` into its own
    /// [`ReadoutBufs`] (0-ULP bit-exact per slot).
    pub fn readout_batch(
        &self,
        batch: &mut B::Batch,
        target: &dyn DraftTargetGpu<B>,
        items: &[(&View<B>, u32, &ReadoutBufs<B>)],
    ) -> Result<()> {
        let cfg = &self.cfg;
        let kit = &self.kit;
        let h = cfg.hidden;
        if items.is_empty() {
            return Err(ops::OpsError::Shape("readout_batch of 0 slots".into()));
        }
        if items.len() == 1 {
            let (hidden, anchor_id, out) = items[0];
            return self.readout(batch, target, hidden, anchor_id, out);
        }
        let facts = target.facts();
        if facts.hidden != h || facts.valid_vocab > cfg.vocab_size {
            return Err(ops::OpsError::Shape(
                "readout_batch: the target's facts differ".into(),
            ));
        }
        let valid = facts.valid_vocab;
        let stride = target.head_stride();
        if stride < valid {
            return Err(ops::OpsError::Shape(format!(
                "readout_batch: head_stride {stride} < valid_vocab {valid}"
            )));
        }
        let k = cfg.selector_top_k;
        let rank = cfg.selector_rank;
        let mut m_tot = 0usize;
        for (i, &(hidden, _, out)) in items.iter().enumerate() {
            let m = out.m;
            if m == 0 || ((m + 1) * h) as u64 > hidden.len || out.k != k {
                return Err(ops::OpsError::Shape(format!(
                    "readout_batch slot {i}: m={m} k={} (want k={k})",
                    out.k
                )));
            }
            m_tot += m;
        }

        let rows_all = kit.scratch(batch, Elem::BF16, (m_tot * h) as u64)?;
        let mut m_off = 0usize;
        for &(hidden, _, out) in items {
            let m = out.m;
            kit.ops.copy(
                batch,
                &hidden.slice(h as u64, (m * h) as u64),
                &rows_all.slice((m_off * h) as u64, (m * h) as u64),
            )?;
            m_off += m;
        }

        let head = self.eval_readout_head(batch, target, &rows_all, m_tot, valid, stride)?;
        let cand_all = kit.scratch(batch, Elem::U32, (m_tot * k) as u64)?;
        let unary_all = kit.scratch(batch, Elem::F32, (m_tot * k) as u64)?;
        self.topk_and_remap_rows(batch, &head, m_tot, k, &cand_all, &unary_all)?;

        let hp_all = kit.scratch(batch, Elem::BF16, (m_tot * rank) as u64)?;
        kit.ops.matmul(
            batch,
            &self.w.hidden_projection,
            &rows_all,
            m_tot as u32,
            &hp_all,
        )?;

        let mut m_off = 0usize;
        for &(_, anchor_id, out) in items {
            let m = out.m;
            kit.ops.copy(
                batch,
                &cand_all.slice((m_off * k) as u64, (m * k) as u64),
                &out.cand,
            )?;
            kit.ops.copy(
                batch,
                &unary_all.slice((m_off * k) as u64, (m * k) as u64),
                &out.unary,
            )?;
            kit.ops.copy(
                batch,
                &hp_all.slice((m_off * rank) as u64, (m * rank) as u64),
                &out.hp,
            )?;
            kernels::edges(
                kit,
                batch,
                &out.cand,
                &out.hp,
                m as u32,
                k as u32,
                rank as u32,
                anchor_id,
                &self.w.pred_cb,
                &self.w.succ_cb,
                &out.edges,
            )?;
            m_off += m;
        }
        Ok(())
    }

    /// Batched 2-slot [`Self::draft_lattice_into_after`]: delegates to
    /// [`Self::draft_lattices_batch_into_after`] (Tier 2).
    #[allow(clippy::type_complexity)]
    pub fn draft_lattices_pair_into_after(
        &self,
        target: &dyn DraftTargetGpu<B>,
        a: PairDraftIn<'_, B>,
        b_in: PairDraftIn<'_, B>,
    ) -> Result<(
        DraftLattice,
        DraftLattice,
        f64,
        std::result::Result<(), gpu_rt::GpuError>,
        std::result::Result<(), gpu_rt::GpuError>,
    )> {
        let (mut lats, wall_s, mut prev_res) =
            self.draft_lattices_batch_into_after(target, [a, b_in])?;
        let lat_b = lats.pop().expect("2 lattices");
        let lat_a = lats.pop().expect("2 lattices");
        let res_b = prev_res.pop().expect("2 results");
        let res_a = prev_res.pop().expect("2 results");
        Ok((lat_a, lat_b, wall_s, res_a, res_b))
    }

    /// Batched N-slot [`Self::draft_lattice_into_after`]: executes **all** `N` slots' DFlash2
    /// block forwards and target `lm_head` readouts in **one** command buffer and **one** GPU
    /// wait, cutting drafter weight traffic by `N×` while overlapping every slot's previous async
    /// commit ticket with draft encoding. Delegates `N == 1` directly to
    /// [`Self::draft_lattice_into_after`] with zero batching overhead.
    #[allow(clippy::type_complexity)]
    pub fn draft_lattices_batch_into_after<'a, I>(
        &self,
        target: &dyn DraftTargetGpu<B>,
        items: I,
    ) -> Result<(
        Vec<DraftLattice>,
        f64,
        Vec<std::result::Result<(), gpu_rt::GpuError>>,
    )>
    where
        I: IntoIterator<Item = PairDraftIn<'a, B>>,
    {
        let mut items: Vec<PairDraftIn<'a, B>> = items.into_iter().collect();
        if items.len() == 1 {
            let it = items.pop().expect("len 1");
            let (lat, wall_s, prev_res) = self.draft_lattice_into_after(
                target, it.ring, it.bufs, it.root, it.anchor, it.m, it.prev,
            )?;
            return Ok((vec![lat], wall_s, vec![prev_res]));
        }
        let rows = self.cfg.block_size;
        let bk = self.kit.backend();
        let n_slots = items.len();
        let bad = n_slots == 0
            || rows > 16
            || items
                .iter()
                .any(|it| it.m == 0 || it.m >= rows || it.m > it.bufs.max_m);
        if bad {
            for it in &mut items {
                if let Some(t) = it.prev.take() {
                    let _ = bk.wait(t);
                }
            }
            let ms: Vec<usize> = items.iter().map(|it| it.m).collect();
            return Err(ops::OpsError::Shape(format!(
                "batch draft n={n_slots} m={ms:?} in {rows} rows"
            )));
        }
        let t0 = Instant::now();
        let h = self.cfg.hidden;
        let mut batch = bk.begin();
        let tot = n_slots * rows;
        let mut ids = vec![self.cfg.mask_id; tot];
        for (i, it) in items.iter().enumerate() {
            ids[i * rows] = it.root;
        }
        let x0 = self.kit.scratch(&mut batch, Elem::BF16, (tot * h) as u64)?;
        target.embed_gpu(&self.kit.ops, &mut batch, &ids, &x0)?;
        let hiddens: Vec<View<B>> = items
            .iter()
            .map(|it| it.bufs.hidden_for(it.m + 1))
            .collect();
        let block_slots: Vec<(&GpuRing<B>, usize, u64, &View<B>)> = items
            .iter()
            .zip(hiddens.iter())
            .map(|(it, hid)| (it.ring, it.m + 1, it.anchor, hid))
            .collect();
        self.block_batch(&mut batch, &x0, rows, &block_slots)?;
        let rbufs: Vec<ReadoutBufs<B>> = items.iter().map(|it| it.bufs.readout_for(it.m)).collect();
        let readout_items: Vec<(&View<B>, u32, &ReadoutBufs<B>)> = hiddens
            .iter()
            .zip(items.iter())
            .zip(rbufs.iter())
            .map(|((hid, it), rb)| (hid, it.root, rb))
            .collect();
        self.readout_batch(&mut batch, target, &readout_items)?;
        let draft_ticket = bk.commit(batch);
        let prev_results: Vec<std::result::Result<(), gpu_rt::GpuError>> = items
            .iter_mut()
            .map(|it| {
                it.prev
                    .take()
                    .map(|t| bk.wait(t).map(|_| ()))
                    .unwrap_or(Ok(()))
            })
            .collect();
        bk.wait(draft_ticket)?;
        let read = |v: &View<B>| -> Result<Vec<u8>> {
            let mut out = vec![0u8; v.bytes() as usize];
            bk.read(&v.buf, v.offset, &mut out)?;
            Ok(out)
        };
        let softcap = target.facts().softcap;
        let mut lats = Vec::with_capacity(n_slots);
        for (it, rb) in items.iter().zip(rbufs.iter()) {
            lats.push(DraftLattice {
                m: it.m,
                k: rb.k,
                cand: host::bytes_u32(&read(&rb.cand)?),
                unary: host::decode_f32(Elem::F32, &read(&rb.unary)?),
                edges: host::decode_f32(Elem::F32, &read(&rb.edges)?),
                softcap,
            });
        }
        Ok((lats, t0.elapsed().as_secs_f64(), prev_results))
    }

    /// Fast serving round reusing `bufs` (zero per-round Metal allocations) and reading back only
    /// `cand`, `unary`, and `edges` (not unused `hidden` or `hp`). Returns `(tokens, wall_seconds)`.
    pub fn draft_chain_into(
        &self,
        target: &dyn DraftTargetGpu<B>,
        ring: &GpuRing<B>,
        bufs: &DraftBufs<B>,
        root: u32,
        anchor: u64,
        m: usize,
    ) -> Result<(Vec<u32>, f64)> {
        self.draft_chain_into_after(target, ring, bufs, root, anchor, m, None)
            .map(|(toks, wall, _)| (toks, wall))
    }

    /// Fast serving round reusing `bufs` (zero per-round Metal allocations), overlapping any
    /// in-flight previous batch ticket `prev` with draft encoding, and returning the full host-side
    /// [`DraftLattice`] (`cand`, `unary`, `edges`) for tree or chain selection (T21 F1/F4).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_lattice_into_after(
        &self,
        target: &dyn DraftTargetGpu<B>,
        ring: &GpuRing<B>,
        bufs: &DraftBufs<B>,
        root: u32,
        anchor: u64,
        m: usize,
        prev: Option<B::Ticket>,
    ) -> Result<(DraftLattice, f64, std::result::Result<(), gpu_rt::GpuError>)> {
        let rows = self.cfg.block_size;
        if m == 0 || m >= rows || m > bufs.max_m {
            let prev_res = prev
                .map(|t| self.kit.backend().wait(t).map(|_| ()))
                .unwrap_or(Ok(()));
            let _ = prev_res;
            return Err(ops::OpsError::Shape(format!(
                "a round of m = {m} in {rows} rows (bufs max {})",
                bufs.max_m
            )));
        }
        let t0 = Instant::now();
        let b = self.kit.backend();
        let h = self.cfg.hidden;
        let mut batch = b.begin();
        let mut ids = [self.cfg.mask_id; 16];
        let ids_slice = if rows <= ids.len() {
            ids[0] = root;
            &ids[..rows]
        } else {
            drop(batch);
            let prev_res = prev.map(|t| b.wait(t).map(|_| ())).unwrap_or(Ok(()));
            let g = self.draft_rows(target, ring, root, anchor, rows, m)?;
            let lattice = DraftLattice {
                m: g.readout.m,
                k: g.readout.k,
                cand: g.readout.cand,
                unary: g.readout.unary,
                edges: g.edges,
                softcap: target.facts().softcap,
            };
            return Ok((lattice, t0.elapsed().as_secs_f64(), prev_res));
        };
        let x0 = self
            .kit
            .scratch(&mut batch, Elem::BF16, (rows * h) as u64)?;
        target.embed_gpu(&self.kit.ops, &mut batch, ids_slice, &x0)?;
        let hidden = bufs.hidden_for(m + 1);
        self.block(&mut batch, ring, &x0, rows, m + 1, anchor, &hidden)?;
        let rbufs = bufs.readout_for(m);
        self.readout(&mut batch, target, &hidden, root, &rbufs)?;
        let draft_ticket = b.commit(batch);
        let prev_res = prev.map(|t| b.wait(t).map(|_| ())).unwrap_or(Ok(()));
        b.wait(draft_ticket)?;
        let read = |v: &View<B>| -> Result<Vec<u8>> {
            let mut out = vec![0u8; v.bytes() as usize];
            b.read(&v.buf, v.offset, &mut out)?;
            Ok(out)
        };
        let lattice = DraftLattice {
            m,
            k: rbufs.k,
            cand: host::bytes_u32(&read(&rbufs.cand)?),
            unary: host::decode_f32(Elem::F32, &read(&rbufs.unary)?),
            edges: host::decode_f32(Elem::F32, &read(&rbufs.edges)?),
            softcap: target.facts().softcap,
        };
        Ok((lattice, t0.elapsed().as_secs_f64(), prev_res))
    }

    /// Like [`Self::draft_chain_into`], but accepts an in-flight previous batch ticket (e.g. an async
    /// `commit_with_ring`) and submits this draft batch to the GPU BEFORE waiting on `prev`, removing the
    /// CPU-GPU bubble between rounds (T21). Returns `(tokens, wall_seconds, prev_wait_result)`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn draft_chain_into_after(
        &self,
        target: &dyn DraftTargetGpu<B>,
        ring: &GpuRing<B>,
        bufs: &DraftBufs<B>,
        root: u32,
        anchor: u64,
        m: usize,
        prev: Option<B::Ticket>,
    ) -> Result<(Vec<u32>, f64, std::result::Result<(), gpu_rt::GpuError>)> {
        let (lattice, wall, prev_res) =
            self.draft_lattice_into_after(target, ring, bufs, root, anchor, m, prev)?;
        Ok((lattice.best_chain().tokens, wall, prev_res))
    }

    /// One round, start to finish: the block `[root, mask × (block − 1)]` at `anchor` (the root's position) over
    /// `ring`, the readout of `m ≤ block − 1` slots, then the chain on the host. Encodes one batch and waits for it.
    pub fn draft(
        &self,
        target: &dyn DraftTargetGpu<B>,
        ring: &GpuRing<B>,
        root: u32,
        anchor: u64,
        m: usize,
    ) -> Result<GpuDraft> {
        let rows = self.cfg.block_size;
        self.draft_rows(target, ring, root, anchor, rows, m)
    }

    /// [`Self::draft`] with a block of `rows ≤ block` rows (`m ≤ rows − 1`).
    pub fn draft_rows(
        &self,
        target: &dyn DraftTargetGpu<B>,
        ring: &GpuRing<B>,
        root: u32,
        anchor: u64,
        rows: usize,
        m: usize,
    ) -> Result<GpuDraft> {
        if m == 0 || m >= rows {
            return Err(ops::OpsError::Shape(format!(
                "a round of m = {m} in {rows} rows"
            )));
        }
        let t0 = Instant::now();
        let b = self.kit.backend();
        let h = self.cfg.hidden;
        let mut batch = b.begin();
        let mut ids = vec![self.cfg.mask_id; rows];
        ids[0] = root;
        let x0 = self
            .kit
            .scratch(&mut batch, Elem::BF16, (rows * h) as u64)?;
        target.embed_gpu(&self.kit.ops, &mut batch, &ids, &x0)?;
        let hidden = View::new(
            b.alloc(((m + 1) * h * 2) as u64, BufKind::Scratch)?,
            Elem::BF16,
            ((m + 1) * h) as u64,
        );
        self.block(&mut batch, ring, &x0, rows, m + 1, anchor, &hidden)?;
        let bufs = ReadoutBufs::alloc(b.as_ref(), &self.cfg, m)?;
        self.readout(&mut batch, target, &hidden, root, &bufs)?;
        let stats = b.wait(b.commit(batch))?;
        let read = |v: &View<B>| -> Result<Vec<u8>> {
            let mut out = vec![0u8; v.bytes() as usize];
            b.read(&v.buf, v.offset, &mut out)?;
            Ok(out)
        };
        let hidden = host::decode_f32(Elem::BF16, &read(&hidden)?);
        let readout = Readout {
            m,
            k: bufs.k,
            cand: host::bytes_u32(&read(&bufs.cand)?),
            unary: host::decode_f32(Elem::F32, &read(&bufs.unary)?),
            hp: host::decode_f32(Elem::BF16, &read(&bufs.hp)?),
        };
        let edges = host::decode_f32(Elem::F32, &read(&bufs.edges)?);
        let chain = path::walk(&readout, &edges, target.facts().softcap);
        Ok(GpuDraft {
            hidden,
            readout,
            edges,
            chain,
            gpu_seconds: stats.gpu_seconds,
            wall_seconds: t0.elapsed().as_secs_f64(),
        })
    }
}

/// The GPU drafter as a [`crate::Proposer`] for one request: its ring and the target's GPU side. `commit` uploads the
/// host taps and appends them in a batch of their own; `propose` runs a round. The `target` that `propose` is handed
/// must state the same facts as the GPU target it holds (the round reads the GPU one).
pub struct GpuProposer<'a, B: Backend> {
    pub drafter: &'a GpuDrafter<B>,
    pub target: &'a dyn DraftTargetGpu<B>,
    pub ring: GpuRing<B>,
}

impl<'a, B: Backend> GpuProposer<'a, B> {
    pub fn new(drafter: &'a GpuDrafter<B>, target: &'a dyn DraftTargetGpu<B>) -> Result<Self> {
        Ok(GpuProposer {
            drafter,
            target,
            ring: drafter.new_ring()?,
        })
    }
}

impl<B: Backend> crate::Proposer for GpuProposer<'_, B> {
    fn commit(&mut self, pos: u64, taps: &[f32]) {
        let d = self.drafter;
        let b = d.kit.backend();
        let mut batch = b.begin();
        let v = d
            .kit
            .upload(&mut batch, Elem::BF16, taps)
            .expect("taps upload");
        d.append(&mut batch, &mut self.ring, &v, 1, pos)
            .expect("context append");
        b.wait(b.commit(batch)).expect("the append ran");
    }

    fn propose(
        &mut self,
        target: &dyn crate::target::DraftTarget,
        root: u32,
        anchor: u64,
        m: usize,
    ) -> Vec<u32> {
        assert_eq!(target.facts(), self.target.facts(), "the round's target");
        if m == 0 {
            return Vec::new();
        }
        let m = m.min(self.drafter.cfg.block_size - 1);
        self.drafter
            .draft(self.target, &self.ring, root, anchor, m)
            .expect("a GPU round")
            .chain
            .tokens
    }
}
