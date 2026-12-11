//! Speculative decoding round for Inkling 2 (DFlash2).
//!
//! One round executes:
//! 1. Root `r`: either already decided on the previous round (`pending`), or chosen from `last`
//!    and delivered to `walk.decided(r)` immediately (if `Stop`, no draft/verify runs).
//! 2. Draft: propose `d_1..=d_m` (`m ≤ min(7, budget_left - 1, ctx_room)`) from either the live
//!    [`dflash::GpuDrafter`] or a host [`dflash::ChainSource`] (scripted / oracle / random).
//! 3. Verify: one tentative decode-rows forward of `[r, d_1..=d_m]` (`1..=8` rows) via
//!    [`model_inkling2::VerifyStep`], capturing taps when the GPU drafter is active.
//! 4. Walk: for `j = 0..m`, call `c = chooser(pos, prior, row[j])` and `walk.decided(c)` BEFORE
//!    choosing the next token. Stop on mismatch (`c != d_{j+1}`) or `WalkNext::Stop`. If all
//!    `m` drafts match and `walk` stays `Free`, choose the bonus token from `row[m]`.
//! 5. Commit: commit `keep` rows (every verified token strictly before the last decided token),
//!    pack rows `0..keep` of the captured taps and append to the slot's [`dflash::GpuRing`] in
//!    one batch, and leave the last decided token in `pending` as the next round's root.
//!
//! Because every verify row is a decode row (EI-D8, EI-D9), `chooser` is pure and called once per
//! position in order, and `walk.decided` runs before the next choice, drafted decoding is
//! token- and logits-byte-identical to plain decoding for every seed.

use std::cell::{OnceCell, RefCell};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use chat::sampler::{BlockVerifyResult, Sampler, VocabTailStats, uniform as sampler_uniform};
use dflash::tree::{solo_vcap_at, vcap_for_streams};
use dflash::{
    AcceptanceModel, ChainSource, CostModel, CostTable, DraftBufs, DraftLattice, DraftTree, Gate,
    GateConfig, GpuDrafter, GpuRing, LookupIndex, LookupProposal, PairDraftIn, TreeSampling,
    build_tree,
};
use gpu_rt::{Backend, MetalBackend, View};
use model_common::ModelError;
use model_inkling2::attend::{MAX_BATCH_DECODE_ROWS, MAX_DECODE_ROWS};
use model_inkling2::model::BatchSlotIn;
use model_inkling2::taps::{InklingDraftTarget, TapBufs};
use model_inkling2::tentative::{BatchCommitRingIn, BatchVerifyIn, VerifyStep};
use model_inkling2::tree::VerifyTree;
use model_inkling2::{Model, ReadoutOpts, Slot};

use crate::seam::{Chooser, CoreError, Row, SpecStep, WalkNext, WalkOutcome, WalkStep};

/// Maximum draft tokens verified per chain round (EI-D7: root + up to 7 drafts = 8 rows).
pub const MAX_CHAIN_DRAFTS: usize = 7;

/// Per-request speculative decoding counters (for the E6 §8.5 summary line and tests).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestSpecStats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub branched_rounds: u64,
    pub plain_ticks: u64,
}

/// Drafter backing for one slot: either a live GPU DFlash2 drafter or a host [`ChainSource`].
pub enum SlotDraftKind {
    Gpu {
        drafter: Arc<GpuDrafter<MetalBackend>>,
        ring: GpuRing<MetalBackend>,
        /// Pre-allocated ring snapshots parallel to `Ckpts` (`0..policy.keep`), tagged with `pos`.
        ckpt_rings: Vec<(Option<u32>, GpuRing<MetalBackend>)>,
        taps: TapBufs<MetalBackend>,
        bufs: Box<DraftBufs<MetalBackend>>,
    },
    Host {
        source: Box<dyn ChainSource>,
    },
}

/// Shared async commit ticket so a batched multi-slot commit is awaited at most once and a
/// single-slot CPU walk error never poisons healthy sibling slots.
#[derive(Clone)]
pub struct PendingCommit {
    inner: Rc<RefCell<PendingCommitState>>,
}

enum PendingCommitState {
    InFlight(<MetalBackend as Backend>::Ticket),
    Claimed,
    Done,
    Failed(String),
}

impl PendingCommit {
    /// Wrap a newly submitted Metal commit ticket.
    pub fn new(ticket: <MetalBackend as Backend>::Ticket) -> Self {
        Self {
            inner: Rc::new(RefCell::new(PendingCommitState::InFlight(ticket))),
        }
    }

    /// Wait for the underlying ticket at most once across all clones sharing this commit.
    pub fn wait(&self, b: &MetalBackend) -> Result<(), CoreError> {
        let mut guard = self.inner.borrow_mut();
        let state = std::mem::replace(&mut *guard, PendingCommitState::Done);
        match state {
            PendingCommitState::InFlight(ticket) => match b.wait(ticket) {
                Ok(_) => Ok(()),
                Err(e) => {
                    let msg = e.to_string();
                    *guard = PendingCommitState::Failed(msg.clone());
                    Err(CoreError::Backend(msg))
                }
            },
            PendingCommitState::Done | PendingCommitState::Claimed => Ok(()),
            PendingCommitState::Failed(msg) => {
                let err = CoreError::Backend(msg.clone());
                *guard = PendingCommitState::Failed(msg);
                Err(err)
            }
        }
    }

    /// Extract the raw ticket once to overlap with next-round draft encoding; siblings sharing the
    /// same commit receive `Ok(None)` and read back the recorded result via [`Self::check_result`].
    pub(crate) fn take_ticket_for_overlap(
        &self,
    ) -> Result<Option<<MetalBackend as Backend>::Ticket>, CoreError> {
        let mut guard = self.inner.borrow_mut();
        let state = std::mem::replace(&mut *guard, PendingCommitState::Done);
        match state {
            PendingCommitState::InFlight(ticket) => {
                *guard = PendingCommitState::Claimed;
                Ok(Some(ticket))
            }
            PendingCommitState::Claimed => {
                *guard = PendingCommitState::Claimed;
                Ok(None)
            }
            PendingCommitState::Done => Ok(None),
            PendingCommitState::Failed(msg) => {
                let err = CoreError::Backend(msg.clone());
                *guard = PendingCommitState::Failed(msg);
                Err(err)
            }
        }
    }

    /// Record the wait outcome of a ticket previously extracted via [`Self::take_ticket_for_overlap`].
    pub(crate) fn finish_overlap(&self, res: &std::result::Result<(), gpu_rt::GpuError>) {
        let mut guard = self.inner.borrow_mut();
        if matches!(*guard, PendingCommitState::Claimed) {
            *guard = match res {
                Ok(()) => PendingCommitState::Done,
                Err(e) => PendingCommitState::Failed(e.to_string()),
            };
        }
    }

    /// Record a non-wait error if an overlapped draft aborted before waiting on the claimed ticket.
    pub(crate) fn finish_overlap_err(&self, msg: String) {
        let mut guard = self.inner.borrow_mut();
        if matches!(*guard, PendingCommitState::Claimed) {
            *guard = PendingCommitState::Failed(msg);
        }
    }

    /// Inspect whether a shared commit has already failed.
    pub(crate) fn check_result(&self) -> Result<(), CoreError> {
        let guard = self.inner.borrow();
        match &*guard {
            PendingCommitState::Failed(msg) => Err(CoreError::Backend(msg.clone())),
            _ => Ok(()),
        }
    }

    /// True once the underlying commit ticket has completed successfully.
    pub fn is_done(&self) -> bool {
        matches!(*self.inner.borrow(), PendingCommitState::Done)
    }

    /// True when two handles reference the same underlying shared commit ticket.
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Per-slot drafter state: ring, checkpoint rings, reusable tap buffers, gate, and request stats.
pub struct SlotDraft {
    pub enabled: bool,
    pub gate: Gate,
    pub gate_cfg: GateConfig,
    pub always_draft: bool,
    pub stats: RequestSpecStats,
    pub kind: SlotDraftKind,
    /// In-flight async commit batch from the previous speculative round (solo or shared, T21/BL5-T2).
    pub pending_commit: Option<PendingCommit>,
    /// Rolling prompt + generation trigram lookup index (T21 F2).
    pub lookup: LookupIndex,
    /// Online acceptance probability calibrator for greedy, sampled, and lookup drafting (T21 F1/F4).
    pub accept_model: AcceptanceModel,
    /// Boot-calibrated hardware cost model restored on every `on_begin` / `on_wipe`.
    pub boot_cost_model: CostModel,
    /// Active hardware cost model for optimal throughput tree sizing (T21 F4).
    pub cost_model: CostModel,
}

impl SlotDraft {
    /// Allocate per-slot GPU drafter state (active ring, `ckpt_keep` checkpoint rings, tap bufs).
    pub fn new_gpu(
        drafter: Arc<GpuDrafter<MetalBackend>>,
        hidden: u32,
        ckpt_keep: usize,
        gate_cfg: GateConfig,
    ) -> Result<Self, ModelError> {
        let ring = drafter.new_ring()?;
        let mut ckpt_rings = Vec::with_capacity(ckpt_keep);
        for _ in 0..ckpt_keep {
            ckpt_rings.push((None, drafter.new_ring()?));
        }
        let taps = TapBufs::alloc(
            drafter.kit.backend().as_ref(),
            drafter.cfg.tap_ids.len() as u32,
            hidden,
        )?;
        let bufs = Box::new(DraftBufs::alloc(
            drafter.kit.backend().as_ref(),
            &drafter.cfg,
        )?);
        Ok(Self {
            enabled: true,
            gate: Gate::new(gate_cfg),
            gate_cfg,
            always_draft: false,
            stats: RequestSpecStats::default(),
            kind: SlotDraftKind::Gpu {
                drafter,
                ring,
                ckpt_rings,
                taps,
                bufs,
            },
            pending_commit: None,
            lookup: LookupIndex::new(),
            accept_model: AcceptanceModel::default(),
            boot_cost_model: CostModel::default(),
            cost_model: CostModel::default(),
        })
    }

    /// Wrap a host [`ChainSource`] (scripted, oracle, or random) for tests.
    pub fn new_host(source: Box<dyn ChainSource>, gate_cfg: GateConfig) -> Self {
        Self {
            enabled: true,
            gate: Gate::new(gate_cfg),
            gate_cfg,
            always_draft: false,
            stats: RequestSpecStats::default(),
            kind: SlotDraftKind::Host { source },
            pending_commit: None,
            lookup: LookupIndex::new(),
            accept_model: AcceptanceModel::default(),
            boot_cost_model: CostModel::default(),
            cost_model: CostModel::default(),
        }
    }

    /// Install a startup-calibrated [`CostModel`] so every request on this slot uses deterministic
    /// hardware-matched optimal stopping without live wall-clock jitter.
    pub fn set_boot_cost_model(&mut self, model: CostModel) {
        self.boot_cost_model = model;
        self.cost_model = model;
    }

    /// Wait for any in-flight async commit from the previous speculative round.
    pub fn flush_commit(
        &mut self,
        b: &MetalBackend,
        slot: &mut Slot<MetalBackend>,
    ) -> Result<(), CoreError> {
        if let Some(pending) = self.pending_commit.take()
            && let Err(e) = pending.wait(b)
        {
            slot.failed = true;
            return Err(e);
        }
        Ok(())
    }

    pub fn max_draft(&self) -> usize {
        match &self.kind {
            SlotDraftKind::Gpu { drafter, .. } => drafter
                .cfg
                .block_size
                .saturating_sub(1)
                .min(MAX_CHAIN_DRAFTS),
            SlotDraftKind::Host { source } => source.max_draft().min(MAX_CHAIN_DRAFTS),
        }
    }

    /// True when backed by a live GPU [`GpuDrafter`].
    pub fn is_gpu(&self) -> bool {
        matches!(self.kind, SlotDraftKind::Gpu { .. })
    }

    /// Serialized host byte size of one checkpoint drafter ring (`0` when not GPU-backed).
    pub fn ckpt_ring_host_bytes(&self) -> u64 {
        match &self.kind {
            SlotDraftKind::Gpu { ring, .. } => ring.host_bytes(),
            SlotDraftKind::Host { .. } => 0,
        }
    }

    /// Serializes the saved checkpoint drafter ring at `pos` to host bytes (`Ok(None)` when no
    /// GPU drafter is attached or `pos` is not present in `ckpt_rings`).
    pub fn ckpt_ring_to_host(&self, pos: u32) -> Result<Option<Vec<u8>>, CoreError> {
        let SlotDraftKind::Gpu {
            drafter,
            ckpt_rings,
            ..
        } = &self.kind
        else {
            return Ok(None);
        };
        let Some((_, saved)) = ckpt_rings.iter().find(|(p, _)| *p == Some(pos)) else {
            return Ok(None);
        };
        saved.to_host(&drafter.kit).map(Some).map_err(backend_err)
    }

    /// Resets per-request state and restores the active drafter ring (and a matching RAM
    /// checkpoint ring at `restore_at`) from serialized disk bytes produced by [`GpuRing::to_host`].
    pub fn on_begin_from_disk(
        &mut self,
        prompt: &[u32],
        restore_at: u32,
        ring_bytes: Option<&[u8]>,
    ) -> Result<(), CoreError> {
        self.enabled = true;
        self.pending_commit = None;
        self.stats = RequestSpecStats::default();
        self.accept_model.reset();
        self.cost_model = self.boot_cost_model;
        self.lookup.reset(prompt);
        self.gate = if self.always_draft {
            Gate::always_draft()
        } else {
            Gate::new(self.gate_cfg)
        };
        match &mut self.kind {
            SlotDraftKind::Gpu {
                drafter,
                ring,
                ckpt_rings,
                ..
            } => {
                for (p, r) in ckpt_rings.iter_mut() {
                    *p = None;
                    r.clear();
                }
                let bytes = ring_bytes.ok_or_else(|| {
                    CoreError::Backend("disk checkpoint missing drafter ring".into())
                })?;
                ring.from_host(&drafter.kit, bytes).map_err(backend_err)?;
                if let Some((slot_pos, saved)) = ckpt_rings.first_mut() {
                    saved.from_host(&drafter.kit, bytes).map_err(backend_err)?;
                    *slot_pos = Some(restore_at);
                }
            }
            SlotDraftKind::Host { source } => {
                source.on_begin(prompt.len());
            }
        }
        Ok(())
    }

    /// Reset per-request gate/stats/lookup/calibrator and restore (or clear) the drafter ring for
    /// `restore_at`.
    pub fn on_begin(
        &mut self,
        prompt: &[u32],
        restore_at: u32,
        batch: Option<&mut <MetalBackend as Backend>::Batch>,
    ) -> Result<(), CoreError> {
        self.enabled = true;
        self.stats = RequestSpecStats::default();
        self.accept_model.reset();
        self.cost_model = self.boot_cost_model;
        self.lookup.reset(prompt);
        self.gate = if self.always_draft {
            Gate::always_draft()
        } else {
            Gate::new(self.gate_cfg)
        };
        match &mut self.kind {
            SlotDraftKind::Gpu {
                drafter,
                ring,
                ckpt_rings,
                ..
            } => {
                if restore_at == 0 {
                    ring.clear();
                } else if let Some(b) = batch {
                    if let Some((_, saved)) =
                        ckpt_rings.iter().find(|(p, _)| *p == Some(restore_at))
                    {
                        if saved.is_empty() {
                            ring.clear();
                        } else {
                            ring.restore(&drafter.kit, b, saved)
                                .map_err(|e| CoreError::Backend(e.to_string()))?;
                        }
                    } else {
                        ring.clear();
                    }
                } else {
                    ring.clear();
                }
                for (p, r) in ckpt_rings.iter_mut() {
                    if p.is_some_and(|pos| pos > restore_at) {
                        *p = None;
                        r.clear();
                    }
                }
            }
            SlotDraftKind::Host { source } => {
                source.on_begin(prompt.len());
            }
        }
        Ok(())
    }

    /// Reset per-request state and fork this slot's drafter ring + saved checkpoint rings from
    /// `src` at `restore_at` (plus any additional `copy_positions`, such as a pinned anchor), in `batch`.
    pub fn on_begin_fork_from(
        &mut self,
        prompt: &[u32],
        restore_at: u32,
        src: &SlotDraft,
        copy_positions: &[u32],
        batch: &mut <MetalBackend as Backend>::Batch,
    ) -> Result<(), CoreError> {
        self.enabled = true;
        self.pending_commit = None;
        self.stats = RequestSpecStats::default();
        self.accept_model.reset();
        self.cost_model = self.boot_cost_model;
        self.lookup.reset(prompt);
        self.gate = if self.always_draft {
            Gate::always_draft()
        } else {
            Gate::new(self.gate_cfg)
        };
        match (&mut self.kind, &src.kind) {
            (
                SlotDraftKind::Gpu {
                    drafter,
                    ring,
                    ckpt_rings,
                    ..
                },
                SlotDraftKind::Gpu {
                    ckpt_rings: src_ckpts,
                    ..
                },
            ) => {
                for (p, r) in ckpt_rings.iter_mut() {
                    *p = None;
                    r.clear();
                }
                if restore_at == 0 {
                    ring.clear();
                } else if let Some((_, saved)) =
                    src_ckpts.iter().find(|(p, _)| *p == Some(restore_at))
                {
                    if saved.is_empty() {
                        ring.clear();
                    } else {
                        ring.restore(&drafter.kit, batch, saved)
                            .map_err(|e| CoreError::Backend(e.to_string()))?;
                    }
                } else {
                    ring.clear();
                }
                let mut dst_i = 0usize;
                for &pos in copy_positions {
                    if pos == 0 || dst_i >= ckpt_rings.len() {
                        continue;
                    }
                    if let Some((_, saved)) = src_ckpts.iter().find(|(p, _)| *p == Some(pos)) {
                        let (dp, dr) = &mut ckpt_rings[dst_i];
                        if saved.is_empty() {
                            dr.clear();
                        } else {
                            dr.restore(&drafter.kit, batch, saved)
                                .map_err(|e| CoreError::Backend(e.to_string()))?;
                        }
                        *dp = Some(pos);
                        dst_i += 1;
                    }
                }
            }
            (SlotDraftKind::Host { source }, _) => {
                source.on_begin(prompt.len());
            }
            _ => {}
        }
        Ok(())
    }

    /// Snapshot the current drafter ring into the checkpoint slot matching `pos` (in `batch`),
    /// evicting `evicted` (when `Ckpts::save_with_pin` reports an eviction) so `ckpt_rings` stays
    /// in lockstep with `Ckpts` including pinned anchors.
    pub fn on_ckpt_save_evicting(
        &mut self,
        pos: u32,
        evicted: Option<u32>,
        batch: &mut <MetalBackend as Backend>::Batch,
    ) -> Result<(), CoreError> {
        let SlotDraftKind::Gpu {
            drafter,
            ring,
            ckpt_rings,
            ..
        } = &mut self.kind
        else {
            return Ok(());
        };
        if ckpt_rings.is_empty() || pos == 0 || ckpt_rings.iter().any(|(p, _)| *p == Some(pos)) {
            return Ok(());
        }
        let idx = evicted
            .and_then(|old| ckpt_rings.iter().position(|(p, _)| *p == Some(old)))
            .or_else(|| ckpt_rings.iter().position(|(p, _)| p.is_none()))
            .unwrap_or_else(|| {
                ckpt_rings
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, (p, _))| *p)
                    .map(|(i, _)| i)
                    .expect("non-empty ckpt_rings")
            });
        let (slot_pos, saved) = &mut ckpt_rings[idx];
        if self.enabled && !ring.is_empty() {
            saved
                .restore(&drafter.kit, batch, ring)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
        } else {
            saved.clear();
        }
        *slot_pos = Some(pos);
        Ok(())
    }

    /// Snapshot the current drafter ring into the checkpoint slot matching `pos` (in `batch`).
    pub fn on_ckpt_save(
        &mut self,
        pos: u32,
        batch: &mut <MetalBackend as Backend>::Batch,
    ) -> Result<(), CoreError> {
        self.on_ckpt_save_evicting(pos, None, batch)
    }

    /// Clear the active ring and all saved checkpoint rings.
    pub fn on_wipe(&mut self) {
        self.pending_commit = None;
        self.cost_model = self.boot_cost_model;
        self.lookup.clear();
        if let SlotDraftKind::Gpu {
            ring, ckpt_rings, ..
        } = &mut self.kind
        {
            ring.clear();
            for (p, r) in ckpt_rings.iter_mut() {
                *p = None;
                r.clear();
            }
        }
    }

    /// One-line per-request speculative decoding summary (E6 §8.5).
    pub fn summary_line(&self) -> Option<String> {
        if !self.enabled || (self.stats.rounds == 0 && self.stats.plain_ticks == 0) {
            return None;
        }
        Some(format!(
            "spec: rounds {} drafted {} accepted {} branched {} plain {} gate {}",
            self.stats.rounds,
            self.stats.drafted,
            self.stats.accepted,
            self.stats.branched_rounds,
            self.stats.plain_ticks,
            self.gate.state().as_str(),
        ))
    }
}

fn backend_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::Backend(e.to_string())
}

/// Precomputed GPU top-k pairs and full-vocab tail stats for one logits row (`512 + 12 B`).
#[derive(Clone, Debug)]
pub(crate) struct TopkRow {
    pub pairs: Vec<(u32, f32)>,
    pub stats: Option<VocabTailStats>,
}

fn to_chat_stats(s: model_inkling2::state::VocabTailStats) -> VocabTailStats {
    VocabTailStats {
        max_logit: s.max_logit,
        sum_exp_t1: s.sum_exp_t1,
        sum_exp_t2: s.sum_exp_t2,
    }
}

/// Opt-in flag (`FERRO_VERIFY_F16_LOGITS=1`) enabling `Elem::F16` logits on sampled non-logprob
/// verify rounds (`M >= 8` on Zipf/T8 heads). Off by default so seeded lossless `W4` identity
/// (`M = 1` vs `M = 8` exact FP32 draw parity) stays unconditional unless explicitly enabled.
fn verify_f16_logits_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FERRO_VERIFY_F16_LOGITS")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Select Inkling 2 verify [`ReadoutOpts`] across one or more choosers:
/// - Pure greedy (`is_plain_greedy && !wants_logprobs`) across all slots -> `greedy_no_softcap()`
///   (exact F32 argmax, skips `tanh` softcap and `topk_vocab_with_stats` exp passes).
/// - All sampled without logprobs AND `FERRO_VERIFY_F16_LOGITS=1` -> `sampled_verify()` (`F16` on
///   `M >= 8` Zipf/T8 heads).
/// - Otherwise (logprobs/confidence, custom test choosers without `draft_hint`, or default sampled)
///   -> exact `f32_softcap()`.
fn inkling_readout_for_choosers<'a>(
    choosers: impl IntoIterator<Item = &'a dyn Chooser>,
) -> ReadoutOpts {
    let mut any = false;
    let mut any_logprobs = false;
    let mut all_plain_greedy = true;
    let mut all_sampled = true;
    for ch in choosers {
        any = true;
        if ch.wants_logprobs() {
            any_logprobs = true;
        }
        match ch.draft_hint() {
            Some(s) if s.is_plain_greedy() => {
                all_sampled = false;
            }
            Some(_) => {
                all_plain_greedy = false;
            }
            None => {
                all_plain_greedy = false;
                all_sampled = false;
            }
        }
    }
    if any && !any_logprobs && all_plain_greedy {
        ReadoutOpts::greedy_no_softcap()
    } else if any && !any_logprobs && all_sampled && verify_f16_logits_enabled() {
        ReadoutOpts::sampled_verify()
    } else {
        ReadoutOpts::f32_softcap()
    }
}

/// One head row: precomputed GPU argmax / top-k (`512 + 12 B` readback) or lazy FP32 host readback.
pub(crate) struct InkRow<'a> {
    pub model: &'a Model<MetalBackend>,
    pub view: &'a View<MetalBackend>,
    pub argmax_out: &'a View<MetalBackend>,
    pub precomputed_argmax: Option<u32>,
    pub precomputed_topk: Option<&'a [(u32, f32)]>,
    pub precomputed_stats: Option<VocabTailStats>,
    pub host: OnceCell<Vec<f32>>,
}

impl<'a> InkRow<'a> {
    pub fn with_stats(
        model: &'a Model<MetalBackend>,
        view: &'a View<MetalBackend>,
        argmax_out: &'a View<MetalBackend>,
        precomputed_argmax: Option<u32>,
        precomputed_topk: Option<&'a [(u32, f32)]>,
        precomputed_stats: Option<VocabTailStats>,
    ) -> Self {
        Self {
            model,
            view,
            argmax_out,
            precomputed_argmax,
            precomputed_topk,
            precomputed_stats,
            host: OnceCell::new(),
        }
    }

    pub fn from_cached(
        model: &'a Model<MetalBackend>,
        view: &'a View<MetalBackend>,
        argmax_out: &'a View<MetalBackend>,
        precomputed_argmax: Option<u32>,
        cached_topk: Option<&'a TopkRow>,
    ) -> Self {
        Self::with_stats(
            model,
            view,
            argmax_out,
            precomputed_argmax,
            cached_topk.map(|t| t.pairs.as_slice()),
            cached_topk.and_then(|t| t.stats),
        )
    }

    pub fn from_verify(
        model: &'a Model<MetalBackend>,
        view: &'a View<MetalBackend>,
        argmax_out: &'a View<MetalBackend>,
        verify: &'a VerifyStep<MetalBackend>,
        row_idx: u32,
    ) -> Self {
        Self::with_stats(
            model,
            view,
            argmax_out,
            verify.argmax(row_idx),
            verify.topk(row_idx),
            verify.topk_stats(row_idx).map(to_chat_stats),
        )
    }
}

impl Row for InkRow<'_> {
    fn argmax(&self) -> Result<u32, CoreError> {
        if let Some(id) = self.precomputed_argmax {
            return Ok(id);
        }
        let b = self.model.cx.backend();
        let mut batch = b.begin();
        self.model
            .cx
            .ops
            .argmax(
                &mut batch,
                self.view,
                1,
                self.view.len as u32,
                self.argmax_out,
            )
            .map_err(backend_err)?;
        b.wait(b.commit(batch)).map_err(backend_err)?;
        let mut raw = [0u8; 4];
        b.read(&self.argmax_out.buf, self.argmax_out.offset, &mut raw)
            .map_err(backend_err)?;
        Ok(u32::from_le_bytes(raw))
    }

    fn topk(&self) -> Option<&[(u32, f32)]> {
        self.precomputed_topk
    }

    fn topk_stats(&self) -> Option<VocabTailStats> {
        self.precomputed_stats
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        if self.host.get().is_none() {
            let row = self.model.read(self.view).map_err(backend_err)?;
            let _ = self.host.set(row);
        }
        Ok(self.host.get().expect("set above"))
    }
}

/// Feed one single token into `slot`, capturing taps and appending to the drafter ring when
/// `draft` is `Some` (armed GPU drafter), returning its logits row and precomputed GPU argmax + top-k + tail stats.
#[allow(clippy::type_complexity)]
pub(crate) fn feed_one(
    model: &Model<MetalBackend>,
    slot_idx: usize,
    ctx_size: u64,
    slot: &mut Slot<MetalBackend>,
    tok: u32,
    draft: Option<&mut SlotDraft>,
) -> Result<(View<MetalBackend>, Option<u32>, Option<TopkRow>), CoreError> {
    let have = u64::from(slot.len());
    if have + 1 > ctx_size {
        return Err(CoreError::ContextExceeded {
            slot: slot_idx,
            have,
            add: 1,
            ctx_size,
        });
    }
    if let Some(d) = draft {
        d.flush_commit(model.cx.backend().as_ref(), slot)?;
        if d.enabled
            && let SlotDraftKind::Gpu {
                drafter,
                ring,
                taps,
                ..
            } = &mut d.kind
        {
            let step =
                VerifyStep::begin(model, slot, &[tok], Some(&drafter.cfg.tap_ids), Some(taps))
                    .map_err(backend_err)?;
            let row = step.row(0);
            let am = step.argmax(0);
            let tk = step.topk(0).map(|pairs| TopkRow {
                pairs: pairs.to_vec(),
                stats: step.topk_stats(0).map(to_chat_stats),
            });
            step.commit_with_ring(model, slot, 1, drafter, ring, taps)
                .map_err(backend_err)?;
            return Ok((row, am, tk));
        }
    }
    let out = model
        .decode_with_topk_stats(slot, &[tok])
        .map_err(backend_err)?;
    let tk_row = (out.topk_k > 0 && out.topk.len() >= out.topk_k as usize).then(|| {
        let mut pairs = out.topk;
        pairs.truncate(out.topk_k as usize);
        TopkRow {
            pairs,
            stats: out.stats.first().copied().map(to_chat_stats),
        }
    });
    Ok((out.logits, out.argmax.first().copied(), tk_row))
}

/// Execute one walked free-token decode step (plain step or speculative round) on `slot`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_walk_step(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    slot_idx: usize,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    draft: Option<&mut SlotDraft>,
    cost: &mut CostTable,
    step: WalkStep<'_>,
) -> Result<WalkOutcome, CoreError> {
    let armed = draft.as_ref().is_some_and(|d| d.enabled) && step.draft;
    if !armed {
        if let Some(d) = draft {
            d.flush_commit(model.cx.backend().as_ref(), slot)?;
        }
        if let Some(ptok) = pending.take() {
            let (row, am, tk) = feed_one(model, slot_idx, ctx_size, slot, ptok, None)?;
            *last = Some(row);
            *last_argmax = am;
            *last_topk = tk;
        }
        let view = last.as_ref().ok_or(CoreError::NoLogits(slot_idx))?;
        let row = InkRow::from_cached(model, view, argmax_out, *last_argmax, last_topk.as_ref());
        let (tok, lp) = step
            .chooser
            .choose_with_logprob(step.pos, step.prior, &row)?;
        let _ = step.walk.decided_with_logprob(tok, lp);
        *pending = Some(tok);
        return Ok(WalkOutcome {
            run: vec![tok],
            spec: SpecStep::default(),
        });
    }

    let d = draft.expect("checked armed");
    let mut prior_ext: Vec<u32> = step.prior.to_vec();
    let mut next_pos: u64 = step.pos;
    let mut delivered: Vec<u32> = Vec::new();

    // Gate in Probe or Plain: decode plain while keeping taps and ring updated (E6 §8.4).
    if !d.gate.should_draft() {
        let t0 = Instant::now();
        if let Some(ptok) = pending.take() {
            let (row, am, tk) = feed_one(model, slot_idx, ctx_size, slot, ptok, Some(d))?;
            *last = Some(row);
            *last_argmax = am;
            *last_topk = tk;
        }
        let view = last.as_ref().ok_or(CoreError::NoLogits(slot_idx))?;
        let row = InkRow::from_cached(model, view, argmax_out, *last_argmax, last_topk.as_ref());
        let (tok, lp) = step
            .chooser
            .choose_with_logprob(next_pos, &prior_ext, &row)?;
        let _ = step.walk.decided_with_logprob(tok, lp);
        *pending = Some(tok);
        delivered.push(tok);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        d.gate.record_plain(wall_ms);
        d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
        cost.record_verify(u64::from(slot.len()), 1, wall_ms);
        return Ok(WalkOutcome {
            run: delivered,
            spec: SpecStep {
                plain_ticks: 1,
                ..SpecStep::default()
            },
        });
    }

    // Step 1: Obtain the root `r` (either already decided on the previous round, or chosen now).
    let root = match pending.take() {
        Some(r) => r,
        None => {
            let view = last.as_ref().ok_or(CoreError::NoLogits(slot_idx))?;
            let row =
                InkRow::from_cached(model, view, argmax_out, *last_argmax, last_topk.as_ref());
            let (r, lp) = step
                .chooser
                .choose_with_logprob(next_pos, &prior_ext, &row)?;
            let wn = step.walk.decided_with_logprob(r, lp);
            delivered.push(r);
            prior_ext.push(r);
            next_pos += 1;
            if wn == WalkNext::Stop {
                *pending = Some(r);
                return Ok(WalkOutcome {
                    run: delivered,
                    spec: SpecStep::default(),
                });
            }
            r
        }
    };

    // Context room for `[root]` at minimum.
    let have = u64::from(slot.len());
    if have + 1 > ctx_size {
        d.flush_commit(model.cx.backend().as_ref(), slot)?;
        *pending = Some(root);
        return Err(CoreError::ContextExceeded {
            slot: slot_idx,
            have,
            add: 1,
            ctx_size,
        });
    }

    let rem_budget = step.walk.remaining_budget();
    if rem_budget == 0 {
        d.flush_commit(model.cx.backend().as_ref(), slot)?;
        *pending = Some(root);
        return Ok(WalkOutcome {
            run: delivered,
            spec: SpecStep::default(),
        });
    }

    // Live GPU drafter: 1..=16-row cost-optimal branching tree + prompt-lookup + target-RNG coupling (T21).
    if matches!(d.kind, SlotDraftKind::Gpu { .. }) {
        return run_gpu_tree_round(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            have,
            rem_budget,
            prior_ext,
            next_pos,
            step.chooser,
            step.walk,
            delivered,
        );
    }

    // `m` is cut by the drafter's max chain length, remaining context, and remaining budget (§9.5).
    // With `rem_budget` tokens still allowed after `root`, `m = rem_budget - 1` drafts plus the
    // bonus token cover at most `rem_budget` tokens with zero wasted verify rows.
    let max_draft = d.max_draft();
    let room_ctx = ctx_size.saturating_sub(have + 1).min(max_draft as u64) as usize;
    let room_budget = (rem_budget - 1).min(max_draft as u32) as usize;
    let m = max_draft.min(room_ctx).min(room_budget);

    if m == 0 {
        return plain_step_from_root(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            &prior_ext,
            next_pos,
            step.chooser,
            step.walk,
            delivered,
        );
    }

    // Step 2: Propose `d_1..=d_m`, overlapping any previous round's async commit with draft encoding (T21).
    let round_t0 = Instant::now();
    let anchor = have;
    let prev_commit = d.pending_commit.take();
    let mut drafts = match &mut d.kind {
        SlotDraftKind::Gpu {
            drafter,
            ring,
            bufs,
            ..
        } => {
            let prev_ticket = match prev_commit.as_ref() {
                Some(pc) => match pc.take_ticket_for_overlap() {
                    Ok(t) => t,
                    Err(e) => {
                        slot.failed = true;
                        return Err(e);
                    }
                },
                None => None,
            };
            let had_ticket = prev_ticket.is_some();
            let target = InklingDraftTarget::from_drafter_cfg(model, &drafter.cfg);
            let (tokens, wall_s, prev_res) = match drafter.draft_chain_into_after(
                &target,
                ring,
                bufs,
                root,
                anchor,
                m,
                prev_ticket,
            ) {
                Ok(v) => v,
                Err(e) => {
                    if had_ticket && let Some(pc) = &prev_commit {
                        if matches!(e, ops::OpsError::Shape(_)) {
                            pc.finish_overlap(&Ok(()));
                        } else {
                            pc.finish_overlap_err(e.to_string());
                        }
                    }
                    return Err(backend_err(e));
                }
            };
            if had_ticket && let Some(pc) = &prev_commit {
                pc.finish_overlap(&prev_res);
            }
            if let Err(e) = prev_res {
                slot.failed = true;
                return Err(backend_err(e));
            }
            cost.record_draft(wall_s * 1000.0);
            tokens
        }
        SlotDraftKind::Host { source } => {
            if let Some(pc) = prev_commit
                && let Err(e) = pc.wait(model.cx.backend().as_ref())
            {
                slot.failed = true;
                return Err(e);
            }
            source.propose(root, anchor, m)
        }
    };
    drafts.truncate(m);
    if let Some(bad_pos) = drafts.iter().position(|&id| id as usize >= model.cfg.vocab) {
        drafts.truncate(bad_pos);
    }

    if drafts.is_empty() {
        return plain_step_from_root(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            &prior_ext,
            next_pos,
            step.chooser,
            step.walk,
            delivered,
        );
    }

    // Step 3: Verify `[root, d_1..=d_k]` as tentative decode rows (with taps if GPU drafter).
    let mut verify_ids = Vec::with_capacity(1 + drafts.len());
    verify_ids.push(root);
    verify_ids.extend_from_slice(&drafts);

    let readout = inkling_readout_for_choosers([step.chooser]);
    let verify_t0 = Instant::now();
    let verify = match &d.kind {
        SlotDraftKind::Gpu { drafter, taps, .. } => VerifyStep::begin_with_readout(
            model,
            slot,
            &verify_ids,
            Some(&drafter.cfg.tap_ids),
            Some(taps),
            readout,
        )
        .map_err(backend_err)?,
        SlotDraftKind::Host { .. } => {
            VerifyStep::begin_with_readout(model, slot, &verify_ids, None, None, readout)
                .map_err(backend_err)?
        }
    };
    cost.record_verify(
        anchor,
        verify_ids.len(),
        verify_t0.elapsed().as_secs_f64() * 1000.0,
    );

    // Step 4: Walk `j = 0..drafts.len()`, delivering each decided token to `walk` BEFORE choosing
    // the next position.
    let mut accepted: u64 = 0;
    let mut keep: u32 = 1;
    let mut next_pending: Option<u32> = None;
    let mut all_accepted_and_free = true;

    for (j, &draft_tok) in drafts.iter().enumerate() {
        let row_view = verify.row(j as u32);
        let row = InkRow::from_verify(model, &row_view, argmax_out, &verify, j as u32);
        let (chosen, lp) = match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
            Ok(v) => v,
            Err(e) => {
                let _ = verify.commit(model, slot, 0);
                return Err(e);
            }
        };
        let wn = step.walk.decided_with_logprob(chosen, lp);
        delivered.push(chosen);
        prior_ext.push(chosen);
        next_pos += 1;

        if chosen == draft_tok {
            accepted += 1;
            if wn == WalkNext::Stop {
                // Accepted `draft_tok` and stopped here: commit `root, d_1..d_{j}` (before `chosen`)
                // and leave `chosen` pending, matching plain decode's lazy-feed invariant.
                keep = (j + 1) as u32;
                next_pending = Some(chosen);
                all_accepted_and_free = false;
                break;
            }
        } else {
            keep = (j + 1) as u32;
            next_pending = Some(chosen);
            all_accepted_and_free = false;
            break;
        }
    }

    if all_accepted_and_free {
        // Every draft matched and `walk` is still Free: choose the bonus token from the final row.
        let bonus_idx = drafts.len() as u32;
        let bonus_view = verify.row(bonus_idx);
        let row = InkRow::from_verify(model, &bonus_view, argmax_out, &verify, bonus_idx);
        let (bonus, lp) = match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
            Ok(v) => v,
            Err(e) => {
                let _ = verify.commit(model, slot, 0);
                return Err(e);
            }
        };
        let _ = step.walk.decided_with_logprob(bonus, lp);
        delivered.push(bonus);
        keep = (1 + drafts.len()) as u32;
        next_pending = Some(bonus);
    }

    // Step 5: Submit async commit of `keep` rows (+ pack taps and append to the drafter ring in one batch).
    // The GPU executes it in strict MTLEvent order before the next round's draft batch, eliminating the CPU-GPU bubble.
    let commit_t0 = Instant::now();
    let ticket = match &mut d.kind {
        SlotDraftKind::Gpu {
            drafter,
            ring,
            taps,
            ..
        } => verify
            .commit_with_ring_async(model, slot, keep, drafter, ring, taps)
            .map_err(backend_err)?,
        SlotDraftKind::Host { .. } => verify
            .commit_async(model, slot, keep)
            .map_err(backend_err)?,
    };
    d.pending_commit = Some(PendingCommit::new(ticket));
    cost.record_commit(keep as usize, commit_t0.elapsed().as_secs_f64() * 1000.0);

    *pending = next_pending;
    *last = None;
    *last_argmax = None;
    *last_topk = None;

    let round_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
    d.gate.record_round(round_ms, u64::from(keep));

    let spec = SpecStep {
        rounds: 1,
        drafted: drafts.len() as u64,
        accepted,
        plain_ticks: 0,
    };
    d.stats.rounds = d.stats.rounds.saturating_add(1);
    d.stats.drafted = d.stats.drafted.saturating_add(spec.drafted);
    d.stats.accepted = d.stats.accepted.saturating_add(spec.accepted);

    Ok(WalkOutcome {
        run: delivered,
        spec,
    })
}

/// Fallback when `m == 0` (e.g. `rem_budget == 1` or scripted source exhausted): feed `root` as one
/// plain decode row (with taps+ring) and choose the next token.
#[allow(clippy::too_many_arguments)]
fn plain_step_from_root(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    slot_idx: usize,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    cost: &mut CostTable,
    root: u32,
    prior_ext: &[u32],
    next_pos: u64,
    chooser: &dyn crate::seam::Chooser,
    walk: &mut dyn crate::seam::Walk,
    mut delivered: Vec<u32>,
) -> Result<WalkOutcome, CoreError> {
    let t0 = Instant::now();
    let (view, am, tk) = feed_one(model, slot_idx, ctx_size, slot, root, Some(d))?;
    *last = Some(view);
    *last_argmax = am;
    *last_topk = tk;
    let row_view = last.as_ref().expect("set above");
    let row = InkRow::from_cached(
        model,
        row_view,
        argmax_out,
        *last_argmax,
        last_topk.as_ref(),
    );
    let (tok, lp) = chooser.choose_with_logprob(next_pos, prior_ext, &row)?;
    let _ = walk.decided_with_logprob(tok, lp);
    *pending = Some(tok);
    delivered.push(tok);
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    d.gate.record_plain(wall_ms);
    d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
    cost.record_verify(u64::from(slot.len()), 1, wall_ms);
    Ok(WalkOutcome {
        run: delivered,
        spec: SpecStep {
            plain_ticks: 1,
            ..SpecStep::default()
        },
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WalkSamplingMode {
    Greedy,
    CoupledSampled,
    Lossless,
}

pub(crate) fn build_tree_sampling<'a>(
    chooser: &'a dyn crate::seam::Chooser,
    prior: &'a [u32],
    next_pos: u64,
    max_depth: usize,
    uniforms: &'a mut [f64; 16],
) -> (TreeSampling<'a>, WalkSamplingMode) {
    match chooser.draft_hint() {
        Some(sampler) if !sampler.is_plain_greedy() => {
            let p = sampler.params();
            if sampler.use_lossless_spec() {
                const DRAFT_RNG_DOMAIN: u64 = 0x517C_C1B7_2722_0A95;
                return (
                    TreeSampling::Lossless {
                        temperature: p.temperature,
                        top_k: p.top_k,
                        top_p: p.top_p,
                        min_p: p.min_p,
                        repetition_penalty: p.repetition_penalty,
                        presence_penalty: p.presence_penalty,
                        frequency_penalty: p.frequency_penalty,
                        logit_bias: &p.logit_bias,
                        prior,
                        draft_seed: sampler.seed_root() ^ DRAFT_RNG_DOMAIN,
                        pos0: next_pos,
                        defined_vocab: sampler.defined_vocab(),
                        masked_ids: sampler.masked_ids(),
                    },
                    WalkSamplingMode::Lossless,
                );
            }
            let u_len = max_depth.min(uniforms.len());
            for (i, u) in uniforms[..u_len].iter_mut().enumerate() {
                *u = sampler_uniform(sampler.seed_root(), next_pos + i as u64);
            }
            let stochastic = p.temperature > 0.0 && p.top_k != 1 && p.top_p > 0.0;
            (
                TreeSampling::Sampled {
                    temperature: p.temperature,
                    top_k: p.top_k,
                    top_p: p.top_p,
                    min_p: p.min_p,
                    repetition_penalty: p.repetition_penalty,
                    presence_penalty: p.presence_penalty,
                    frequency_penalty: p.frequency_penalty,
                    logit_bias: &p.logit_bias,
                    prior,
                    uniforms: &uniforms[..u_len],
                    defined_vocab: sampler.defined_vocab(),
                    masked_ids: sampler.masked_ids(),
                },
                if stochastic {
                    WalkSamplingMode::CoupledSampled
                } else {
                    WalkSamplingMode::Greedy
                },
            )
        }
        _ => (TreeSampling::Greedy, WalkSamplingMode::Greedy),
    }
}

/// Live GPU drafter speculative round with cost-optimal `1..=16`-row tree verify, prompt/output
/// n-gram lookup (including 0-ms drafter skip on strong matches), depth-aware tree cost scaling,
/// and target-RNG-coupled (seeded) or lossless rejection-sampled (unseeded) tree verification.
#[allow(clippy::too_many_arguments)]
fn run_gpu_tree_round(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    slot_idx: usize,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    cost: &mut CostTable,
    root: u32,
    have: u64,
    rem_budget: u32,
    prior_ext: Vec<u32>,
    next_pos: u64,
    chooser: &dyn crate::seam::Chooser,
    walk: &mut dyn crate::seam::Walk,
    delivered: Vec<u32>,
) -> Result<WalkOutcome, CoreError> {
    let anchor = have;
    let ctx_rem = ctx_size.saturating_sub(have) as usize;
    let lookup_max_depth = (rem_budget.saturating_sub(1) as usize)
        .min((MAX_DECODE_ROWS as usize).min(ctx_rem).saturating_sub(1));

    if ctx_rem < 2 || lookup_max_depth == 0 {
        return plain_step_from_root(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            &prior_ext,
            next_pos,
            chooser,
            walk,
            delivered,
        );
    }

    // Keep lookup index synced with all generated tokens up to `root`.
    let lookup_prop = if prior_ext.last() == Some(&root) {
        d.lookup.sync_generated(&prior_ext);
        d.lookup.propose(lookup_max_depth)
    } else {
        None
    };

    // Fast lookup path: when a long, reliable prompt/output match covers the round, skip the GPU
    // drafter forward pass completely (0 ms draft!) and verify up to a 16-row lookup chain.
    let skip_drafter = lookup_prop.as_ref().is_some_and(|lp| {
        d.accept_model
            .can_skip_drafter(lp.match_len, lp.tokens.len(), lookup_max_depth)
    });

    let kv_is_q8 = d.cost_model.kv_elem_bytes <= 1.25;
    let max_rows =
        solo_vcap_at(MAX_DECODE_ROWS as usize, anchor, kv_is_q8, skip_drafter).min(ctx_rem);
    let max_depth = (rem_budget.saturating_sub(1) as usize).min(max_rows.saturating_sub(1));

    if max_rows < 2 || max_depth == 0 {
        return plain_step_from_root(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            &prior_ext,
            next_pos,
            chooser,
            walk,
            delivered,
        );
    }

    // Prepare tree sampling mode (seed-exact RNG-coupled for seeded requests; lossless rejection
    // sampling for unseeded stochastic requests).
    let mut uniforms = [0.0_f64; 16];
    let (sampling_mode, walk_mode) =
        build_tree_sampling(chooser, &prior_ext, next_pos, max_depth, &mut uniforms);

    let round_t0 = Instant::now();
    let prev_commit = d.pending_commit.take();

    let lattice = if skip_drafter {
        if let Some(pc) = prev_commit
            && let Err(e) = pc.wait(model.cx.backend().as_ref())
        {
            slot.failed = true;
            return Err(e);
        }
        None
    } else {
        let SlotDraftKind::Gpu {
            drafter,
            ring,
            bufs,
            ..
        } = &mut d.kind
        else {
            unreachable!("checked SlotDraftKind::Gpu")
        };
        let draft_m = max_depth
            .min(drafter.cfg.block_size.saturating_sub(1))
            .min(bufs.max_m);
        let target = InklingDraftTarget::from_drafter_cfg(model, &drafter.cfg);
        let prev_ticket = match prev_commit.as_ref() {
            Some(pc) => match pc.take_ticket_for_overlap() {
                Ok(t) => t,
                Err(e) => {
                    slot.failed = true;
                    return Err(e);
                }
            },
            None => None,
        };
        let had_ticket = prev_ticket.is_some();
        let (lat, wall_s, prev_res) = match drafter.draft_lattice_into_after(
            &target,
            ring,
            bufs,
            root,
            anchor,
            draft_m,
            prev_ticket,
        ) {
            Ok(v) => v,
            Err(e) => {
                if had_ticket && let Some(pc) = &prev_commit {
                    if matches!(e, ops::OpsError::Shape(_)) {
                        pc.finish_overlap(&Ok(()));
                    } else {
                        pc.finish_overlap_err(e.to_string());
                    }
                }
                return Err(backend_err(e));
            }
        };
        if had_ticket && let Some(pc) = &prev_commit {
            pc.finish_overlap(&prev_res);
        }
        if let Err(e) = prev_res {
            slot.failed = true;
            return Err(backend_err(e));
        }
        let draft_ms = wall_s * 1000.0;
        cost.record_draft(draft_ms);
        Some(lat)
    };

    let tree_cost = d.cost_model.tree_cost_at(lattice.is_some(), anchor);
    let draft_tree = build_tree(
        root,
        lattice.as_ref(),
        lookup_prop.as_ref(),
        max_rows,
        max_depth,
        &sampling_mode,
        &d.accept_model,
        tree_cost,
        model.cfg.vocab as u32,
    );

    if draft_tree.ids.len() <= 1 {
        return plain_step_from_root(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            &prior_ext,
            next_pos,
            chooser,
            walk,
            delivered,
        );
    }

    let vtree = VerifyTree::from_parents(&draft_tree.parents).map_err(backend_err)?;
    let readout = inkling_readout_for_choosers([chooser]);
    let verify_t0 = Instant::now();
    let verify = match &d.kind {
        SlotDraftKind::Gpu { drafter, taps, .. } => VerifyStep::begin_tree_with_readout(
            model,
            slot,
            &draft_tree.ids,
            Some(&vtree),
            Some(&drafter.cfg.tap_ids),
            Some(taps),
            readout,
        )
        .map_err(backend_err)?,
        SlotDraftKind::Host { .. } => unreachable!("checked SlotDraftKind::Gpu"),
    };
    let verify_ms = verify_t0.elapsed().as_secs_f64() * 1000.0;
    cost.record_verify(anchor, draft_tree.ids.len(), verify_ms);

    let round_ms = round_t0.elapsed().as_secs_f64() * 1000.0;
    walk_verified_tree(
        model,
        argmax_out,
        slot,
        last,
        last_argmax,
        last_topk,
        pending,
        d,
        cost,
        verify,
        &draft_tree,
        walk_mode,
        prior_ext,
        next_pos,
        chooser,
        walk,
        delivered,
        round_ms,
    )
}

fn row_target_dist(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    verify: &VerifyStep<MetalBackend>,
    row_idx: u32,
    sampler: &Sampler,
    prior: &[u32],
) -> Result<Vec<(u32, f64)>, CoreError> {
    let row_view = verify.row(row_idx);
    let row = InkRow::from_verify(model, &row_view, argmax_out, verify, row_idx);
    if let Some(pairs) = row.topk()
        && let Some(dist) = sampler.try_dist_from_topk_with_stats(prior, pairs, row.topk_stats())
    {
        return Ok(dist);
    }
    let logits = row.logits()?;
    Ok(sampler.dist_from_logits(prior, logits))
}

fn observe_lossless_node(
    accept_model: &mut AcceptanceModel,
    draft_tree: &DraftTree,
    node: usize,
    is_primary: bool,
    hit: bool,
) {
    if draft_tree.from_lookup[node] {
        accept_model.observe_lookup(hit);
    }
    if is_primary {
        let rp = draft_tree.raw_prob[node];
        if rp > 0.0 {
            let slot_d = (draft_tree.depth[node] as usize).saturating_sub(1);
            accept_model.observe_lossless(rp, slot_d, hit);
        }
    }
}

/// Result of the CPU-only verification walk of one verified [`DraftTree`] prior to GPU store
/// commit + drafter ring append (allowing multi-slot rounds to batch all surviving commits).
struct WalkedTreeMeta {
    accepted_path: Vec<u32>,
    accepted: u64,
    drafted: u64,
    branched: bool,
    next_pending: Option<u32>,
    delivered: Vec<u32>,
}

/// Pure CPU walk of a verified [`DraftTree`] in strict position order (EI-D8 bit-exact when
/// seeded; provably lossless Block Verification with sibling fallback when unseeded `T > 0`),
/// updating `accept_model`. On any chooser error, immediately commits this slot with `keep = 0`
/// so sibling slots in a batched round are never poisoned.
#[allow(clippy::too_many_arguments)]
fn walk_verified_tree_cpu(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    accept_model: &mut AcceptanceModel,
    verify: VerifyStep<MetalBackend>,
    draft_tree: &DraftTree,
    walk_mode: WalkSamplingMode,
    mut prior_ext: Vec<u32>,
    mut next_pos: u64,
    chooser: &dyn crate::seam::Chooser,
    walk: &mut dyn crate::seam::Walk,
    mut delivered: Vec<u32>,
) -> Result<(VerifyStep<MetalBackend>, WalkedTreeMeta), CoreError> {
    let mut accepted: u64 = 0;
    let mut accepted_path: Vec<u32> = Vec::with_capacity(draft_tree.ids.len());
    let mut cur_row: usize = 0;
    let next_pending: Option<u32>;

    if walk_mode == WalkSamplingMode::Lossless
        && let Some(sampler) = chooser.draft_hint()
    {
        'bv_outer: loop {
            let mut chain_parents: Vec<usize> = Vec::with_capacity(draft_tree.ids.len());
            let mut chain_nodes: Vec<usize> = Vec::with_capacity(draft_tree.ids.len());
            let mut walk_row = cur_row;
            while let Some(&primary_child) = draft_tree.children_of[walk_row].first() {
                chain_parents.push(walk_row);
                chain_nodes.push(primary_child);
                walk_row = primary_child;
            }

            if chain_nodes.is_empty() {
                accepted_path.push(cur_row as u32);
                let row_view = verify.row(cur_row as u32);
                let row =
                    InkRow::from_verify(model, &row_view, argmax_out, &verify, cur_row as u32);
                let (chosen, lp) = match chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = verify.commit(model, slot, 0);
                        return Err(e);
                    }
                };
                let _ = walk.decided_with_logprob(chosen, lp);
                delivered.push(chosen);
                next_pending = Some(chosen);
                break 'bv_outer;
            }

            let gamma = chain_nodes.len();
            let mut target_ps: Vec<Vec<(u32, f64)>> = Vec::with_capacity(gamma);
            let mut chain_prior = prior_ext.clone();
            for (idx, &parent_row) in chain_parents.iter().enumerate() {
                let dist = match row_target_dist(
                    model,
                    argmax_out,
                    &verify,
                    parent_row as u32,
                    sampler,
                    &chain_prior,
                ) {
                    Ok(d) => d,
                    Err(e) => {
                        let _ = verify.commit(model, slot, 0);
                        return Err(e);
                    }
                };
                target_ps.push(dist);
                chain_prior.push(draft_tree.ids[chain_nodes[idx]]);
            }

            let draft_ids: Vec<u32> = chain_nodes.iter().map(|&c| draft_tree.ids[c]).collect();
            let proposal_qs: Vec<&[(u32, f64)]> = chain_nodes
                .iter()
                .map(|&c| draft_tree.proposal_q[c].as_slice())
                .collect();
            let target_slices: Vec<&[(u32, f64)]> = target_ps.iter().map(Vec::as_slice).collect();

            let (tau, residual_opt) = match sampler.verify_lossless_block(
                next_pos,
                &draft_ids,
                &proposal_qs,
                &target_slices,
            ) {
                BlockVerifyResult::AcceptAll => (gamma, None),
                BlockVerifyResult::AcceptPrefix {
                    accepted: t,
                    residual,
                } => (t, Some(residual)),
            };

            accepted_path.push(cur_row as u32);
            for (idx, &c) in chain_nodes[..tau].iter().enumerate() {
                let tok = draft_tree.ids[c];
                let parent_row = chain_parents[idx] as u32;
                let row_view = verify.row(parent_row);
                let row = InkRow::from_verify(model, &row_view, argmax_out, &verify, parent_row);
                let lp = match chooser.logprob_for_token(tok, &row) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = verify.commit(model, slot, 0);
                        return Err(e);
                    }
                };
                let wn = walk.decided_with_logprob(tok, lp);
                delivered.push(tok);
                prior_ext.push(tok);
                next_pos += 1;
                accepted += 1;
                observe_lossless_node(accept_model, draft_tree, c, true, true);
                if wn == WalkNext::Stop {
                    next_pending = Some(tok);
                    break 'bv_outer;
                }
                accepted_path.push(c as u32);
            }

            if tau == gamma {
                let row_view = verify.row(walk_row as u32);
                let row =
                    InkRow::from_verify(model, &row_view, argmax_out, &verify, walk_row as u32);
                let (bonus, lp) = match chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = verify.commit(model, slot, 0);
                        return Err(e);
                    }
                };
                let _ = walk.decided_with_logprob(bonus, lp);
                delivered.push(bonus);
                next_pending = Some(bonus);
                break 'bv_outer;
            }

            let reject_parent = chain_parents[tau];
            let rejected_c = chain_nodes[tau];
            observe_lossless_node(accept_model, draft_tree, rejected_c, true, false);

            let residual = residual_opt.expect("AcceptPrefix carries residual");
            let siblings = &draft_tree.children_of[reject_parent][1..];
            if siblings.is_empty() {
                let rec = sampler.sample_from_dist(next_pos, &residual);
                let row_view = verify.row(reject_parent as u32);
                let row = InkRow::from_verify(
                    model,
                    &row_view,
                    argmax_out,
                    &verify,
                    reject_parent as u32,
                );
                let lp = match chooser.logprob_for_token(rec, &row) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = verify.commit(model, slot, 0);
                        return Err(e);
                    }
                };
                let _ = walk.decided_with_logprob(rec, lp);
                delivered.push(rec);
                next_pending = Some(rec);
                break 'bv_outer;
            }

            let sib_proposals: Vec<(u32, &[(u32, f64)])> = siblings
                .iter()
                .map(|&s| (draft_tree.ids[s], draft_tree.proposal_q[s].as_slice()))
                .collect();
            let (matched_sib_idx, tok) =
                sampler.verify_lossless_children(next_pos, &residual, &sib_proposals);

            let row_view = verify.row(reject_parent as u32);
            let row =
                InkRow::from_verify(model, &row_view, argmax_out, &verify, reject_parent as u32);
            let lp = match chooser.logprob_for_token(tok, &row) {
                Ok(v) => v,
                Err(e) => {
                    let _ = verify.commit(model, slot, 0);
                    return Err(e);
                }
            };
            let wn = walk.decided_with_logprob(tok, lp);
            delivered.push(tok);
            prior_ext.push(tok);
            next_pos += 1;

            for (sib_pos, &s) in siblings.iter().enumerate() {
                observe_lossless_node(
                    accept_model,
                    draft_tree,
                    s,
                    false,
                    matched_sib_idx == Some(sib_pos),
                );
            }

            if let Some(sib_pos) = matched_sib_idx {
                let sib_row = siblings[sib_pos];
                accepted += 1;
                if wn == WalkNext::Stop {
                    next_pending = Some(tok);
                    break 'bv_outer;
                }
                cur_row = sib_row;
            } else {
                next_pending = Some(tok);
                break 'bv_outer;
            }
        }
    } else {
        loop {
            accepted_path.push(cur_row as u32);
            let row_view = verify.row(cur_row as u32);
            let row = InkRow::from_verify(model, &row_view, argmax_out, &verify, cur_row as u32);
            let children = &draft_tree.children_of[cur_row];

            let (tok, lp) = match chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                Ok(v) => v,
                Err(e) => {
                    let _ = verify.commit(model, slot, 0);
                    return Err(e);
                }
            };
            let matched_child = children.iter().copied().find(|&c| draft_tree.ids[c] == tok);

            let wn = walk.decided_with_logprob(tok, lp);
            delivered.push(tok);
            prior_ext.push(tok);
            next_pos += 1;

            if children.is_empty() {
                next_pending = Some(tok);
                break;
            }

            for &c in children {
                let hit = matched_child == Some(c);
                let slot_d = (draft_tree.depth[c] as usize).saturating_sub(1);
                if draft_tree.from_lookup[c] {
                    accept_model.observe_lookup(hit);
                }
                let rp = draft_tree.raw_prob[c];
                if rp > 0.0 {
                    match walk_mode {
                        WalkSamplingMode::CoupledSampled => {
                            accept_model.observe_sampled(rp, slot_d, hit);
                        }
                        WalkSamplingMode::Greedy => {
                            accept_model.observe_greedy(rp, slot_d, hit);
                        }
                        WalkSamplingMode::Lossless => unreachable!("handled above"),
                    }
                }
            }

            if let Some(child_row) = matched_child {
                accepted += 1;
                if wn == WalkNext::Stop {
                    next_pending = Some(tok);
                    break;
                }
                cur_row = child_row;
            } else {
                next_pending = Some(tok);
                break;
            }
        }
    }

    Ok((
        verify,
        WalkedTreeMeta {
            accepted_path,
            accepted,
            drafted: (draft_tree.ids.len() - 1) as u64,
            branched: !draft_tree.is_chain(),
            next_pending,
            delivered,
        },
    ))
}

/// Finalize per-slot state and counters after its tree commit ticket has been submitted.
#[allow(clippy::too_many_arguments)]
fn finalize_walked_tree_slot(
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    commit: PendingCommit,
    meta: WalkedTreeMeta,
    amortized_round_ms: f64,
) -> WalkOutcome {
    let keep = meta.accepted_path.len();
    d.pending_commit = Some(commit);

    *pending = meta.next_pending;
    *last = None;
    *last_argmax = None;
    *last_topk = None;

    d.gate.record_round(amortized_round_ms, keep as u64);

    let spec = SpecStep {
        rounds: 1,
        drafted: meta.drafted,
        accepted: meta.accepted,
        plain_ticks: 0,
    };
    d.stats.rounds = d.stats.rounds.saturating_add(1);
    d.stats.drafted = d.stats.drafted.saturating_add(spec.drafted);
    d.stats.accepted = d.stats.accepted.saturating_add(spec.accepted);
    if meta.branched {
        d.stats.branched_rounds = d.stats.branched_rounds.saturating_add(1);
    }

    WalkOutcome {
        run: meta.delivered,
        spec,
    }
}

/// Commit one walked tree slot solo (used by 1-slot rounds and 1-survivor fallback).
#[allow(clippy::too_many_arguments)]
fn commit_walked_tree_solo(
    model: &Model<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    cost: &mut CostTable,
    verify: VerifyStep<MetalBackend>,
    meta: WalkedTreeMeta,
    amortized_round_ms: f64,
) -> Result<WalkOutcome, CoreError> {
    let keep = meta.accepted_path.len();
    let commit_t0 = Instant::now();
    let ticket = match &mut d.kind {
        SlotDraftKind::Gpu {
            drafter,
            ring,
            taps,
            ..
        } => verify
            .commit_path_with_ring_async(model, slot, &meta.accepted_path, drafter, ring, taps)
            .map_err(backend_err)?,
        SlotDraftKind::Host { .. } => unreachable!("checked SlotDraftKind::Gpu"),
    };
    cost.record_commit(keep, commit_t0.elapsed().as_secs_f64() * 1000.0);
    Ok(finalize_walked_tree_slot(
        last,
        last_argmax,
        last_topk,
        pending,
        d,
        PendingCommit::new(ticket),
        meta,
        amortized_round_ms,
    ))
}

/// Walk a verified [`DraftTree`] in strict position order (EI-D8 bit-exact when seeded; provably
/// lossless Block Verification with sibling fallback when unseeded `T > 0`), update `accept_model`,
/// and submit the async path commit + ring append (for solo GPU tree rounds).
#[allow(clippy::too_many_arguments)]
fn walk_verified_tree(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    cost: &mut CostTable,
    verify: VerifyStep<MetalBackend>,
    draft_tree: &DraftTree,
    walk_mode: WalkSamplingMode,
    prior_ext: Vec<u32>,
    next_pos: u64,
    chooser: &dyn crate::seam::Chooser,
    walk: &mut dyn crate::seam::Walk,
    delivered: Vec<u32>,
    amortized_round_ms: f64,
) -> Result<WalkOutcome, CoreError> {
    let (verify, meta) = walk_verified_tree_cpu(
        model,
        argmax_out,
        slot,
        &mut d.accept_model,
        verify,
        draft_tree,
        walk_mode,
        prior_ext,
        next_pos,
        chooser,
        walk,
        delivered,
    )?;
    commit_walked_tree_solo(
        model,
        slot,
        last,
        last_argmax,
        last_topk,
        pending,
        d,
        cost,
        verify,
        meta,
        amortized_round_ms,
    )
}

/// Run a single-slot GPU draft lattice overlapped with an optional previous [`PendingCommit`],
/// recording the wait outcome back into the shared commit handle.
#[allow(clippy::too_many_arguments)]
fn draft_lattice_with_prev(
    drafter: &GpuDrafter<MetalBackend>,
    target: &InklingDraftTarget<'_, MetalBackend>,
    ring: &GpuRing<MetalBackend>,
    bufs: &DraftBufs<MetalBackend>,
    root: u32,
    anchor: u64,
    m: usize,
    prev_commit: Option<PendingCommit>,
) -> Result<(DraftLattice, f64), CoreError> {
    let prev_ticket = match prev_commit.as_ref() {
        Some(pc) => pc.take_ticket_for_overlap()?,
        None => None,
    };
    let had_ticket = prev_ticket.is_some();
    match drafter.draft_lattice_into_after(target, ring, bufs, root, anchor, m, prev_ticket) {
        Ok((lat, wall_s, prev_res)) => {
            if had_ticket && let Some(pc) = &prev_commit {
                pc.finish_overlap(&prev_res);
            }
            if let Err(e) = prev_res {
                return Err(backend_err(e));
            }
            if let Some(pc) = &prev_commit {
                pc.check_result()?;
            }
            Ok((lat, wall_s))
        }
        Err(e) => {
            if had_ticket && let Some(pc) = &prev_commit {
                if matches!(e, ops::OpsError::Shape(_)) {
                    pc.finish_overlap(&Ok(()));
                } else {
                    pc.finish_overlap_err(e.to_string());
                }
            }
            Err(backend_err(e))
        }
    }
}

/// Per-slot state bundle borrowed for [`run_walk_step_pair`] (Tier 2).
pub(crate) struct PairSlotCtx<'a> {
    pub slot_idx: usize,
    pub slot: &'a mut Slot<MetalBackend>,
    pub last: &'a mut Option<View<MetalBackend>>,
    pub last_argmax: &'a mut Option<u32>,
    pub last_topk: &'a mut Option<TopkRow>,
    pub pending: &'a mut Option<u32>,
    pub draft: Option<&'a mut SlotDraft>,
}

enum PairPrep {
    Done(Result<WalkOutcome, CoreError>),
    Ready {
        root: u32,
        have: u64,
        rem_budget: u32,
        prior_ext: Vec<u32>,
        next_pos: u64,
        delivered: Vec<u32>,
    },
}

fn prep_pair_gpu_slot(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    s: &mut PairSlotCtx<'_>,
    step: &mut WalkStep<'_>,
) -> PairPrep {
    let mut prior_ext: Vec<u32> = step.prior.to_vec();
    let mut next_pos: u64 = step.pos;
    let mut delivered: Vec<u32> = Vec::new();

    let root = match s.pending.take() {
        Some(r) => r,
        None => {
            let Some(view) = s.last.as_ref() else {
                return PairPrep::Done(Err(CoreError::NoLogits(s.slot_idx)));
            };
            let row = InkRow::from_cached(
                model,
                view,
                argmax_out,
                *s.last_argmax,
                s.last_topk.as_ref(),
            );
            let (r, lp) = match step.chooser.choose_with_logprob(next_pos, &prior_ext, &row) {
                Ok(v) => v,
                Err(e) => return PairPrep::Done(Err(e)),
            };
            let wn = step.walk.decided_with_logprob(r, lp);
            delivered.push(r);
            prior_ext.push(r);
            next_pos += 1;
            if wn == WalkNext::Stop {
                *s.pending = Some(r);
                return PairPrep::Done(Ok(WalkOutcome {
                    run: delivered,
                    spec: SpecStep::default(),
                }));
            }
            r
        }
    };

    let have = u64::from(s.slot.len());
    if have + 1 > ctx_size {
        if let Some(d) = s.draft.as_deref_mut()
            && let Err(e) = d.flush_commit(model.cx.backend().as_ref(), s.slot)
        {
            return PairPrep::Done(Err(e));
        }
        *s.pending = Some(root);
        return PairPrep::Done(Err(CoreError::ContextExceeded {
            slot: s.slot_idx,
            have,
            add: 1,
            ctx_size,
        }));
    }

    let rem_budget = step.walk.remaining_budget();
    if rem_budget == 0 {
        if let Some(d) = s.draft.as_deref_mut()
            && let Err(e) = d.flush_commit(model.cx.backend().as_ref(), s.slot)
        {
            return PairPrep::Done(Err(e));
        }
        *s.pending = Some(root);
        return PairPrep::Done(Ok(WalkOutcome {
            run: delivered,
            spec: SpecStep::default(),
        }));
    }

    PairPrep::Ready {
        root,
        have,
        rem_budget,
        prior_ext,
        next_pos,
        delivered,
    }
}

/// Finish one GPU-drafted slot solo from an already-built [`DraftTree`]: used on single-slot
/// fallbacks inside [`run_walk_step_pair`] so an error or short tree on one slot never aborts the
/// peer.
#[allow(clippy::too_many_arguments)]
fn finish_gpu_slot_with_tree(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    slot_idx: usize,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    cost: &mut CostTable,
    root: u32,
    anchor: u64,
    dt: &DraftTree,
    walk_mode: WalkSamplingMode,
    p_ext: Vec<u32>,
    n_pos: u64,
    ch: &dyn crate::seam::Chooser,
    wk: &mut dyn crate::seam::Walk,
    deliv: Vec<u32>,
) -> Result<WalkOutcome, CoreError> {
    if dt.ids.len() <= 1 {
        return plain_step_from_root(
            model,
            argmax_out,
            ctx_size,
            slot_idx,
            slot,
            last,
            last_argmax,
            last_topk,
            pending,
            d,
            cost,
            root,
            &p_ext,
            n_pos,
            ch,
            wk,
            deliv,
        );
    }
    let vt = VerifyTree::from_parents(&dt.parents).map_err(backend_err)?;
    let readout = inkling_readout_for_choosers([ch]);
    let vt0 = Instant::now();
    let ver = match &d.kind {
        SlotDraftKind::Gpu { drafter, taps, .. } => VerifyStep::begin_tree_with_readout(
            model,
            slot,
            &dt.ids,
            Some(&vt),
            Some(&drafter.cfg.tap_ids),
            Some(taps),
            readout,
        )
        .map_err(backend_err)?,
        SlotDraftKind::Host { .. } => unreachable!(),
    };
    let v_ms = vt0.elapsed().as_secs_f64() * 1000.0;
    cost.record_verify(anchor, dt.ids.len(), v_ms);
    walk_verified_tree(
        model,
        argmax_out,
        slot,
        last,
        last_argmax,
        last_topk,
        pending,
        d,
        cost,
        ver,
        dt,
        walk_mode,
        p_ext,
        n_pos,
        ch,
        wk,
        deliv,
        v_ms,
    )
}

/// Build one slot's [`DraftTree`] from an optional drafted lattice and finish it solo.
#[allow(clippy::too_many_arguments)]
fn finish_gpu_slot_from_lattice(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    slot_idx: usize,
    slot: &mut Slot<MetalBackend>,
    last: &mut Option<View<MetalBackend>>,
    last_argmax: &mut Option<u32>,
    last_topk: &mut Option<TopkRow>,
    pending: &mut Option<u32>,
    d: &mut SlotDraft,
    cost: &mut CostTable,
    root: u32,
    anchor: u64,
    max_rows: usize,
    max_depth: usize,
    lattice: Option<&DraftLattice>,
    lookup: Option<&LookupProposal>,
    sampling: &TreeSampling<'_>,
    walk_mode: WalkSamplingMode,
    p_ext: &[u32],
    n_pos: u64,
    ch: &dyn crate::seam::Chooser,
    wk: &mut dyn crate::seam::Walk,
    deliv: Vec<u32>,
) -> Result<WalkOutcome, CoreError> {
    let tree_cost = d.cost_model.tree_cost_at(lattice.is_some(), anchor);
    let dt = build_tree(
        root,
        lattice,
        lookup,
        max_rows,
        max_depth,
        sampling,
        &d.accept_model,
        tree_cost,
        model.cfg.vocab as u32,
    );
    finish_gpu_slot_with_tree(
        model,
        argmax_out,
        ctx_size,
        slot_idx,
        slot,
        last,
        last_argmax,
        last_topk,
        pending,
        d,
        cost,
        root,
        anchor,
        &dt,
        walk_mode,
        p_ext.to_vec(),
        n_pos,
        ch,
        wk,
        deliv,
    )
}

/// Batched 2-slot walked decode step (`a.slot_idx != b.slot_idx`, Tier 2):
/// - When both slots are unarmed (`!armed_a && !armed_b`) with pending tokens, feeds both in **one**
///   `Model::decode_pair_with_topk` (`2` rows, `1` weight read).
/// - When both slots have armed GPU drafters in `should_draft()`, runs **one** batched `DFlash2`
///   `draft_lattices_pair_into_after` (`8 + 8 = 16` rows, `1` drafter + `lm_head` read) and **one**
///   `8 + 8 = 16`-row `VerifyStep::begin_trees_pair` (`1` target trunk + `lm_head` read), cutting
///   2-slot `pair` weight traffic by 50% with 0-ULP bit-identity per slot (`R-row`, `EI-D8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_walk_step_pair(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    mut a: PairSlotCtx<'_>,
    mut step_a: WalkStep<'_>,
    mut b: PairSlotCtx<'_>,
    mut step_b: WalkStep<'_>,
    cost: &mut CostTable,
) -> (
    Result<WalkOutcome, CoreError>,
    Result<WalkOutcome, CoreError>,
) {
    let pair_slot_max_rows = vcap_for_streams(2, MAX_DECODE_ROWS as usize);

    let armed_a = a.draft.as_ref().is_some_and(|d| d.enabled) && step_a.draft;
    let armed_b = b.draft.as_ref().is_some_and(|d| d.enabled) && step_b.draft;

    // Fast path 1: both slots plain (`--no-drafter` or `enable_drafter: false`).
    if !armed_a
        && !armed_b
        && a.pending.is_some()
        && b.pending.is_some()
        && u64::from(a.slot.len()) < ctx_size
        && u64::from(b.slot.len()) < ctx_size
    {
        if let Some(da) = a.draft.as_deref_mut()
            && let Err(ea) = da.flush_commit(model.cx.backend().as_ref(), a.slot)
        {
            let rb = run_walk_step(
                model,
                argmax_out,
                ctx_size,
                b.slot_idx,
                b.slot,
                b.last,
                b.last_argmax,
                b.last_topk,
                b.pending,
                b.draft,
                cost,
                step_b,
            );
            return (Err(ea), rb);
        }
        if let Some(db) = b.draft.as_deref_mut()
            && let Err(eb) = db.flush_commit(model.cx.backend().as_ref(), b.slot)
        {
            let ra = run_walk_step(
                model,
                argmax_out,
                ctx_size,
                a.slot_idx,
                a.slot,
                a.last,
                a.last_argmax,
                a.last_topk,
                a.pending,
                a.draft,
                cost,
                step_a,
            );
            return (ra, Err(eb));
        }
        let ptok_a = a.pending.take().expect("checked is_some");
        let ptok_b = b.pending.take().expect("checked is_some");
        match model.decode_pair_with_topk_stats(a.slot, &[ptok_a], b.slot, &[ptok_b]) {
            Ok((mut out_a, mut out_b)) => {
                *a.last = Some(out_a.logits);
                *a.last_argmax = out_a.argmax.first().copied();
                *a.last_topk = (out_a.topk_k > 0 && out_a.topk.len() >= out_a.topk_k as usize)
                    .then(|| {
                        out_a.topk.truncate(out_a.topk_k as usize);
                        TopkRow {
                            pairs: out_a.topk,
                            stats: out_a.stats.first().copied().map(to_chat_stats),
                        }
                    });
                *b.last = Some(out_b.logits);
                *b.last_argmax = out_b.argmax.first().copied();
                *b.last_topk = (out_b.topk_k > 0 && out_b.topk.len() >= out_b.topk_k as usize)
                    .then(|| {
                        out_b.topk.truncate(out_b.topk_k as usize);
                        TopkRow {
                            pairs: out_b.topk,
                            stats: out_b.stats.first().copied().map(to_chat_stats),
                        }
                    });
                let finish_plain = |idx: usize,
                                    last: &Option<View<MetalBackend>>,
                                    last_am: Option<u32>,
                                    last_tk: Option<&TopkRow>,
                                    pend: &mut Option<u32>,
                                    st: WalkStep<'_>|
                 -> Result<WalkOutcome, CoreError> {
                    let view = last.as_ref().ok_or(CoreError::NoLogits(idx))?;
                    let row = InkRow::from_cached(model, view, argmax_out, last_am, last_tk);
                    let (tok, lp) = st.chooser.choose_with_logprob(st.pos, st.prior, &row)?;
                    let _ = st.walk.decided_with_logprob(tok, lp);
                    *pend = Some(tok);
                    Ok(WalkOutcome {
                        run: vec![tok],
                        spec: SpecStep::default(),
                    })
                };
                let ra = finish_plain(
                    a.slot_idx,
                    a.last,
                    *a.last_argmax,
                    a.last_topk.as_ref(),
                    a.pending,
                    step_a,
                );
                let rb = finish_plain(
                    b.slot_idx,
                    b.last,
                    *b.last_argmax,
                    b.last_topk.as_ref(),
                    b.pending,
                    step_b,
                );
                return (ra, rb);
            }
            Err(e) => {
                if !(a.slot.failed && b.slot.failed) {
                    // A pre-encoding refusal on one slot left the peer intact: run each slot
                    // independently so a single-slot refusal never aborts a healthy peer.
                    *a.pending = Some(ptok_a);
                    *b.pending = Some(ptok_b);
                    let ra = run_walk_step(
                        model,
                        argmax_out,
                        ctx_size,
                        a.slot_idx,
                        a.slot,
                        a.last,
                        a.last_argmax,
                        a.last_topk,
                        a.pending,
                        a.draft,
                        cost,
                        step_a,
                    );
                    let rb = run_walk_step(
                        model,
                        argmax_out,
                        ctx_size,
                        b.slot_idx,
                        b.slot,
                        b.last,
                        b.last_argmax,
                        b.last_topk,
                        b.pending,
                        b.draft,
                        cost,
                        step_b,
                    );
                    return (ra, rb);
                }
                let msg = e.to_string();
                return (
                    Err(CoreError::Backend(msg.clone())),
                    Err(CoreError::Backend(msg)),
                );
            }
        }
    }

    // Fast path 2: both slots have armed GPU drafters in `should_draft()`.
    let both_gpu_draft = armed_a
        && armed_b
        && a.draft
            .as_ref()
            .is_some_and(|d| d.gate.should_draft() && matches!(d.kind, SlotDraftKind::Gpu { .. }))
        && b.draft
            .as_ref()
            .is_some_and(|d| d.gate.should_draft() && matches!(d.kind, SlotDraftKind::Gpu { .. }));

    if !both_gpu_draft {
        let ra = run_walk_step(
            model,
            argmax_out,
            ctx_size,
            a.slot_idx,
            a.slot,
            a.last,
            a.last_argmax,
            a.last_topk,
            a.pending,
            a.draft,
            cost,
            step_a,
        );
        let rb = run_walk_step(
            model,
            argmax_out,
            ctx_size,
            b.slot_idx,
            b.slot,
            b.last,
            b.last_argmax,
            b.last_topk,
            b.pending,
            b.draft,
            cost,
            step_b,
        );
        return (ra, rb);
    }

    let prep_a = prep_pair_gpu_slot(model, argmax_out, ctx_size, &mut a, &mut step_a);
    let prep_b = prep_pair_gpu_slot(model, argmax_out, ctx_size, &mut b, &mut step_b);

    let (
        (root_a, have_a, rem_budget_a, prior_a, next_pos_a, delivered_a),
        (root_b, have_b, rem_budget_b, prior_b, next_pos_b, delivered_b),
    ) = match (prep_a, prep_b) {
        (PairPrep::Done(ra), PairPrep::Done(rb)) => return (ra, rb),
        (
            PairPrep::Done(ra),
            PairPrep::Ready {
                root,
                have,
                rem_budget,
                prior_ext,
                next_pos,
                delivered,
            },
        ) => {
            let db = b.draft.expect("checked gpu draft");
            let rb = run_gpu_tree_round(
                model,
                argmax_out,
                ctx_size,
                b.slot_idx,
                b.slot,
                b.last,
                b.last_argmax,
                b.last_topk,
                b.pending,
                db,
                cost,
                root,
                have,
                rem_budget,
                prior_ext,
                next_pos,
                step_b.chooser,
                step_b.walk,
                delivered,
            );
            return (ra, rb);
        }
        (
            PairPrep::Ready {
                root,
                have,
                rem_budget,
                prior_ext,
                next_pos,
                delivered,
            },
            PairPrep::Done(rb),
        ) => {
            let da = a.draft.expect("checked gpu draft");
            let ra = run_gpu_tree_round(
                model,
                argmax_out,
                ctx_size,
                a.slot_idx,
                a.slot,
                a.last,
                a.last_argmax,
                a.last_topk,
                a.pending,
                da,
                cost,
                root,
                have,
                rem_budget,
                prior_ext,
                next_pos,
                step_a.chooser,
                step_a.walk,
                delivered,
            );
            return (ra, rb);
        }
        (
            PairPrep::Ready {
                root: ra_root,
                have: ha,
                rem_budget: rba,
                prior_ext: pa,
                next_pos: npa,
                delivered: dla,
            },
            PairPrep::Ready {
                root: rb_root,
                have: hb,
                rem_budget: rbb,
                prior_ext: pb,
                next_pos: npb,
                delivered: dlb,
            },
        ) => (
            (ra_root, ha, rba, pa, npa, dla),
            (rb_root, hb, rbb, pb, npb, dlb),
        ),
    };

    let da = a.draft.expect("checked gpu draft");
    let db = b.draft.expect("checked gpu draft");

    let max_rows_a = pair_slot_max_rows.min((ctx_size - have_a) as usize);
    let max_depth_a = ((rem_budget_a - 1) as usize).min(max_rows_a.saturating_sub(1));
    let max_rows_b = pair_slot_max_rows.min((ctx_size - have_b) as usize);
    let max_depth_b = ((rem_budget_b - 1) as usize).min(max_rows_b.saturating_sub(1));

    if max_rows_a < 2 || max_depth_a == 0 || max_rows_b < 2 || max_depth_b == 0 {
        let ra = run_gpu_tree_round(
            model,
            argmax_out,
            ctx_size,
            a.slot_idx,
            a.slot,
            a.last,
            a.last_argmax,
            a.last_topk,
            a.pending,
            da,
            cost,
            root_a,
            have_a,
            rem_budget_a,
            prior_a,
            next_pos_a,
            step_a.chooser,
            step_a.walk,
            delivered_a,
        );
        let rb = run_gpu_tree_round(
            model,
            argmax_out,
            ctx_size,
            b.slot_idx,
            b.slot,
            b.last,
            b.last_argmax,
            b.last_topk,
            b.pending,
            db,
            cost,
            root_b,
            have_b,
            rem_budget_b,
            prior_b,
            next_pos_b,
            step_b.chooser,
            step_b.walk,
            delivered_b,
        );
        return (ra, rb);
    }

    let lookup_a = if prior_a.last() == Some(&root_a) {
        da.lookup.sync_generated(&prior_a);
        da.lookup.propose(max_depth_a)
    } else {
        None
    };
    let lookup_b = if prior_b.last() == Some(&root_b) {
        db.lookup.sync_generated(&prior_b);
        db.lookup.propose(max_depth_b)
    } else {
        None
    };

    let mut uniforms_a = [0.0_f64; 16];
    let (sampling_a, is_sampled_a) = build_tree_sampling(
        step_a.chooser,
        &prior_a,
        next_pos_a,
        max_depth_a,
        &mut uniforms_a,
    );

    let mut uniforms_b = [0.0_f64; 16];
    let (sampling_b, is_sampled_b) = build_tree_sampling(
        step_b.chooser,
        &prior_b,
        next_pos_b,
        max_depth_b,
        &mut uniforms_b,
    );

    let round_t0 = Instant::now();
    let prev_a = da.pending_commit.take();
    let prev_b = db.pending_commit.take();

    let skip_a = lookup_a.as_ref().is_some_and(|lp| {
        da.accept_model
            .can_skip_drafter(lp.match_len, lp.tokens.len(), max_depth_a)
    });
    let skip_b = lookup_b.as_ref().is_some_and(|lp| {
        db.accept_model
            .can_skip_drafter(lp.match_len, lp.tokens.len(), max_depth_b)
    });

    let bk = model.cx.backend().as_ref();
    let (lattice_a, lattice_b) = match (skip_a, skip_b) {
        (true, true) => {
            let err_a = prev_a
                .as_ref()
                .and_then(|ta| ta.wait(bk).err())
                .inspect(|_| {
                    a.slot.failed = true;
                });
            let err_b = prev_b
                .as_ref()
                .and_then(|tb| tb.wait(bk).err())
                .inspect(|_| {
                    b.slot.failed = true;
                });
            match (err_a, err_b) {
                (Some(ea), Some(eb)) => return (Err(ea), Err(eb)),
                (Some(ea), None) => {
                    let rb = finish_gpu_slot_from_lattice(
                        model,
                        argmax_out,
                        ctx_size,
                        b.slot_idx,
                        b.slot,
                        b.last,
                        b.last_argmax,
                        b.last_topk,
                        b.pending,
                        db,
                        cost,
                        root_b,
                        have_b,
                        max_rows_b,
                        max_depth_b,
                        None,
                        lookup_b.as_ref(),
                        &sampling_b,
                        is_sampled_b,
                        &prior_b,
                        next_pos_b,
                        step_b.chooser,
                        step_b.walk,
                        delivered_b,
                    );
                    return (Err(ea), rb);
                }
                (None, Some(eb)) => {
                    let ra = finish_gpu_slot_from_lattice(
                        model,
                        argmax_out,
                        ctx_size,
                        a.slot_idx,
                        a.slot,
                        a.last,
                        a.last_argmax,
                        a.last_topk,
                        a.pending,
                        da,
                        cost,
                        root_a,
                        have_a,
                        max_rows_a,
                        max_depth_a,
                        None,
                        lookup_a.as_ref(),
                        &sampling_a,
                        is_sampled_a,
                        &prior_a,
                        next_pos_a,
                        step_a.chooser,
                        step_a.walk,
                        delivered_a,
                    );
                    return (ra, Err(eb));
                }
                (None, None) => (None, None),
            }
        }
        (false, true) => {
            if let Some(tb) = prev_b
                && let Err(e) = tb.wait(bk)
            {
                b.slot.failed = true;
                da.pending_commit = prev_a;
                let ra = run_gpu_tree_round(
                    model,
                    argmax_out,
                    ctx_size,
                    a.slot_idx,
                    a.slot,
                    a.last,
                    a.last_argmax,
                    a.last_topk,
                    a.pending,
                    da,
                    cost,
                    root_a,
                    have_a,
                    rem_budget_a,
                    prior_a,
                    next_pos_a,
                    step_a.chooser,
                    step_a.walk,
                    delivered_a,
                );
                return (ra, Err(e));
            }
            let SlotDraftKind::Gpu {
                drafter,
                ring,
                bufs,
                ..
            } = &mut da.kind
            else {
                unreachable!()
            };
            let dm = max_depth_a
                .min(drafter.cfg.block_size.saturating_sub(1))
                .min(bufs.max_m);
            let target = InklingDraftTarget::from_drafter_cfg(model, &drafter.cfg);
            let draft_res =
                draft_lattice_with_prev(drafter, &target, ring, bufs, root_a, have_a, dm, prev_a);
            match draft_res {
                Ok((lat, wall_s)) => {
                    cost.record_draft(wall_s * 1000.0);
                    (Some(lat), None)
                }
                Err(err) => {
                    a.slot.failed = true;
                    let rb = finish_gpu_slot_from_lattice(
                        model,
                        argmax_out,
                        ctx_size,
                        b.slot_idx,
                        b.slot,
                        b.last,
                        b.last_argmax,
                        b.last_topk,
                        b.pending,
                        db,
                        cost,
                        root_b,
                        have_b,
                        max_rows_b,
                        max_depth_b,
                        None,
                        lookup_b.as_ref(),
                        &sampling_b,
                        is_sampled_b,
                        &prior_b,
                        next_pos_b,
                        step_b.chooser,
                        step_b.walk,
                        delivered_b,
                    );
                    return (Err(err), rb);
                }
            }
        }
        (true, false) => {
            if let Some(ta) = prev_a
                && let Err(e) = ta.wait(bk)
            {
                a.slot.failed = true;
                db.pending_commit = prev_b;
                let rb = run_gpu_tree_round(
                    model,
                    argmax_out,
                    ctx_size,
                    b.slot_idx,
                    b.slot,
                    b.last,
                    b.last_argmax,
                    b.last_topk,
                    b.pending,
                    db,
                    cost,
                    root_b,
                    have_b,
                    rem_budget_b,
                    prior_b,
                    next_pos_b,
                    step_b.chooser,
                    step_b.walk,
                    delivered_b,
                );
                return (Err(e), rb);
            }
            let SlotDraftKind::Gpu {
                drafter,
                ring,
                bufs,
                ..
            } = &mut db.kind
            else {
                unreachable!()
            };
            let dm = max_depth_b
                .min(drafter.cfg.block_size.saturating_sub(1))
                .min(bufs.max_m);
            let target = InklingDraftTarget::from_drafter_cfg(model, &drafter.cfg);
            let draft_res =
                draft_lattice_with_prev(drafter, &target, ring, bufs, root_b, have_b, dm, prev_b);
            match draft_res {
                Ok((lat, wall_s)) => {
                    cost.record_draft(wall_s * 1000.0);
                    (None, Some(lat))
                }
                Err(err) => {
                    b.slot.failed = true;
                    let ra = finish_gpu_slot_from_lattice(
                        model,
                        argmax_out,
                        ctx_size,
                        a.slot_idx,
                        a.slot,
                        a.last,
                        a.last_argmax,
                        a.last_topk,
                        a.pending,
                        da,
                        cost,
                        root_a,
                        have_a,
                        max_rows_a,
                        max_depth_a,
                        None,
                        lookup_a.as_ref(),
                        &sampling_a,
                        is_sampled_a,
                        &prior_a,
                        next_pos_a,
                        step_a.chooser,
                        step_a.walk,
                        delivered_a,
                    );
                    return (ra, Err(err));
                }
            }
        }
        (false, false) => {
            let (
                SlotDraftKind::Gpu {
                    drafter: drafter_a,
                    ring: ring_a,
                    bufs: bufs_a,
                    ..
                },
                SlotDraftKind::Gpu {
                    drafter: drafter_b,
                    ring: ring_b,
                    bufs: bufs_b,
                    ..
                },
            ) = (&mut da.kind, &mut db.kind)
            else {
                unreachable!()
            };
            let dm_a = max_depth_a
                .min(drafter_a.cfg.block_size.saturating_sub(1))
                .min(bufs_a.max_m);
            let dm_b = max_depth_b
                .min(drafter_b.cfg.block_size.saturating_sub(1))
                .min(bufs_b.max_m);
            let target = InklingDraftTarget::from_drafter_cfg(model, &drafter_a.cfg);
            if Arc::ptr_eq(drafter_a, drafter_b) && drafter_a.cfg.block_size <= 8 {
                let ta_res = match prev_a.as_ref() {
                    Some(pc) => pc.take_ticket_for_overlap(),
                    None => Ok(None),
                };
                let tb_res = match prev_b.as_ref() {
                    Some(pc) => pc.take_ticket_for_overlap(),
                    None => Ok(None),
                };
                if ta_res.is_err() || tb_res.is_err() {
                    if let Ok(Some(t)) = ta_res {
                        let r = bk.wait(t).map(|_| ());
                        if let Some(pc) = &prev_a {
                            pc.finish_overlap(&r);
                        }
                    }
                    if let Ok(Some(t)) = tb_res {
                        let r = bk.wait(t).map(|_| ());
                        if let Some(pc) = &prev_b {
                            pc.finish_overlap(&r);
                        }
                    }
                    let err_a = prev_a.as_ref().and_then(|pc| pc.check_result().err());
                    let err_b = prev_b.as_ref().and_then(|pc| pc.check_result().err());
                    match (err_a, err_b) {
                        (Some(ea), Some(eb)) => {
                            a.slot.failed = true;
                            b.slot.failed = true;
                            return (Err(ea), Err(eb));
                        }
                        (Some(ea), None) => {
                            a.slot.failed = true;
                            let rb = run_gpu_tree_round(
                                model,
                                argmax_out,
                                ctx_size,
                                b.slot_idx,
                                b.slot,
                                b.last,
                                b.last_argmax,
                                b.last_topk,
                                b.pending,
                                db,
                                cost,
                                root_b,
                                have_b,
                                rem_budget_b,
                                prior_b,
                                next_pos_b,
                                step_b.chooser,
                                step_b.walk,
                                delivered_b,
                            );
                            return (Err(ea), rb);
                        }
                        (None, Some(eb)) => {
                            b.slot.failed = true;
                            let ra = run_gpu_tree_round(
                                model,
                                argmax_out,
                                ctx_size,
                                a.slot_idx,
                                a.slot,
                                a.last,
                                a.last_argmax,
                                a.last_topk,
                                a.pending,
                                da,
                                cost,
                                root_a,
                                have_a,
                                rem_budget_a,
                                prior_a,
                                next_pos_a,
                                step_a.chooser,
                                step_a.walk,
                                delivered_a,
                            );
                            return (ra, Err(eb));
                        }
                        (None, None) => unreachable!("checked ta_res.is_err() || tb_res.is_err()"),
                    }
                }
                let ta = ta_res.expect("checked ok");
                let tb = tb_res.expect("checked ok");
                let had_ta = ta.is_some();
                let had_tb = tb.is_some();
                match drafter_a.draft_lattices_pair_into_after(
                    &target,
                    PairDraftIn {
                        ring: ring_a,
                        bufs: bufs_a,
                        root: root_a,
                        anchor: have_a,
                        m: dm_a,
                        prev: ta,
                    },
                    PairDraftIn {
                        ring: ring_b,
                        bufs: bufs_b,
                        root: root_b,
                        anchor: have_b,
                        m: dm_b,
                        prev: tb,
                    },
                ) {
                    Ok((la, lb, _wall_s, pra, prb)) => {
                        if had_ta && let Some(pc) = &prev_a {
                            pc.finish_overlap(&pra);
                        }
                        if had_tb && let Some(pc) = &prev_b {
                            pc.finish_overlap(&prb);
                        }
                        let err_a = pra
                            .err()
                            .map(backend_err)
                            .or_else(|| prev_a.as_ref().and_then(|pc| pc.check_result().err()));
                        let err_b = prb
                            .err()
                            .map(backend_err)
                            .or_else(|| prev_b.as_ref().and_then(|pc| pc.check_result().err()));
                        match (err_a, err_b) {
                            (Some(ea), Some(eb)) => {
                                a.slot.failed = true;
                                b.slot.failed = true;
                                return (Err(ea), Err(eb));
                            }
                            (Some(ea), None) => {
                                a.slot.failed = true;
                                let rb = finish_gpu_slot_from_lattice(
                                    model,
                                    argmax_out,
                                    ctx_size,
                                    b.slot_idx,
                                    b.slot,
                                    b.last,
                                    b.last_argmax,
                                    b.last_topk,
                                    b.pending,
                                    db,
                                    cost,
                                    root_b,
                                    have_b,
                                    max_rows_b,
                                    max_depth_b,
                                    Some(&lb),
                                    lookup_b.as_ref(),
                                    &sampling_b,
                                    is_sampled_b,
                                    &prior_b,
                                    next_pos_b,
                                    step_b.chooser,
                                    step_b.walk,
                                    delivered_b,
                                );
                                return (Err(ea), rb);
                            }
                            (None, Some(eb)) => {
                                b.slot.failed = true;
                                let ra = finish_gpu_slot_from_lattice(
                                    model,
                                    argmax_out,
                                    ctx_size,
                                    a.slot_idx,
                                    a.slot,
                                    a.last,
                                    a.last_argmax,
                                    a.last_topk,
                                    a.pending,
                                    da,
                                    cost,
                                    root_a,
                                    have_a,
                                    max_rows_a,
                                    max_depth_a,
                                    Some(&la),
                                    lookup_a.as_ref(),
                                    &sampling_a,
                                    is_sampled_a,
                                    &prior_a,
                                    next_pos_a,
                                    step_a.chooser,
                                    step_a.walk,
                                    delivered_a,
                                );
                                return (ra, Err(eb));
                            }
                            (None, None) => {
                                // Do not record paired draft timing into the shared single-slot CostTable.
                                (Some(la), Some(lb))
                            }
                        }
                    }
                    Err(ops::OpsError::Shape(_)) => {
                        if had_ta && let Some(pc) = &prev_a {
                            pc.finish_overlap(&Ok(()));
                        }
                        if had_tb && let Some(pc) = &prev_b {
                            pc.finish_overlap(&Ok(()));
                        }
                        // Pre-encoding shape refusal before GPU commit: fall back to independent
                        // solo rounds so a bad input on one slot never aborts the healthy peer.
                        let ra = run_gpu_tree_round(
                            model,
                            argmax_out,
                            ctx_size,
                            a.slot_idx,
                            a.slot,
                            a.last,
                            a.last_argmax,
                            a.last_topk,
                            a.pending,
                            da,
                            cost,
                            root_a,
                            have_a,
                            rem_budget_a,
                            prior_a,
                            next_pos_a,
                            step_a.chooser,
                            step_a.walk,
                            delivered_a,
                        );
                        let rb = run_gpu_tree_round(
                            model,
                            argmax_out,
                            ctx_size,
                            b.slot_idx,
                            b.slot,
                            b.last,
                            b.last_argmax,
                            b.last_topk,
                            b.pending,
                            db,
                            cost,
                            root_b,
                            have_b,
                            rem_budget_b,
                            prior_b,
                            next_pos_b,
                            step_b.chooser,
                            step_b.walk,
                            delivered_b,
                        );
                        return (ra, rb);
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        if had_ta && let Some(pc) = &prev_a {
                            pc.finish_overlap_err(msg.clone());
                        }
                        if had_tb && let Some(pc) = &prev_b {
                            pc.finish_overlap_err(msg.clone());
                        }
                        a.slot.failed = true;
                        b.slot.failed = true;
                        return (
                            Err(CoreError::Backend(msg.clone())),
                            Err(CoreError::Backend(msg)),
                        );
                    }
                }
            } else {
                let draft_a = draft_lattice_with_prev(
                    drafter_a, &target, ring_a, bufs_a, root_a, have_a, dm_a, prev_a,
                );
                let (la, wall_a) = match draft_a {
                    Ok(v) => v,
                    Err(err) => {
                        a.slot.failed = true;
                        db.pending_commit = prev_b;
                        let rb = run_gpu_tree_round(
                            model,
                            argmax_out,
                            ctx_size,
                            b.slot_idx,
                            b.slot,
                            b.last,
                            b.last_argmax,
                            b.last_topk,
                            b.pending,
                            db,
                            cost,
                            root_b,
                            have_b,
                            rem_budget_b,
                            prior_b,
                            next_pos_b,
                            step_b.chooser,
                            step_b.walk,
                            delivered_b,
                        );
                        return (Err(err), rb);
                    }
                };
                cost.record_draft(wall_a * 1000.0);
                let target_b = InklingDraftTarget::from_drafter_cfg(model, &drafter_b.cfg);
                let draft_b = draft_lattice_with_prev(
                    drafter_b, &target_b, ring_b, bufs_b, root_b, have_b, dm_b, prev_b,
                );
                let (lb, wall_b) = match draft_b {
                    Ok(v) => v,
                    Err(err) => {
                        b.slot.failed = true;
                        let ra = finish_gpu_slot_from_lattice(
                            model,
                            argmax_out,
                            ctx_size,
                            a.slot_idx,
                            a.slot,
                            a.last,
                            a.last_argmax,
                            a.last_topk,
                            a.pending,
                            da,
                            cost,
                            root_a,
                            have_a,
                            max_rows_a,
                            max_depth_a,
                            Some(&la),
                            lookup_a.as_ref(),
                            &sampling_a,
                            is_sampled_a,
                            &prior_a,
                            next_pos_a,
                            step_a.chooser,
                            step_a.walk,
                            delivered_a,
                        );
                        return (ra, Err(err));
                    }
                };
                cost.record_draft(wall_b * 1000.0);
                (Some(la), Some(lb))
            }
        }
    };

    let tree_cost_a = da.cost_model.tree_cost_at(lattice_a.is_some(), have_a);
    let tree_a = build_tree(
        root_a,
        lattice_a.as_ref(),
        lookup_a.as_ref(),
        max_rows_a,
        max_depth_a,
        &sampling_a,
        &da.accept_model,
        tree_cost_a,
        model.cfg.vocab as u32,
    );
    let tree_cost_b = db.cost_model.tree_cost_at(lattice_b.is_some(), have_b);
    let tree_b = build_tree(
        root_b,
        lattice_b.as_ref(),
        lookup_b.as_ref(),
        max_rows_b,
        max_depth_b,
        &sampling_b,
        &db.accept_model,
        tree_cost_b,
        model.cfg.vocab as u32,
    );

    if tree_a.ids.len() <= 1 || tree_b.ids.len() <= 1 {
        let ra = finish_gpu_slot_with_tree(
            model,
            argmax_out,
            ctx_size,
            a.slot_idx,
            a.slot,
            a.last,
            a.last_argmax,
            a.last_topk,
            a.pending,
            da,
            cost,
            root_a,
            have_a,
            &tree_a,
            is_sampled_a,
            prior_a,
            next_pos_a,
            step_a.chooser,
            step_a.walk,
            delivered_a,
        );
        let rb = finish_gpu_slot_with_tree(
            model,
            argmax_out,
            ctx_size,
            b.slot_idx,
            b.slot,
            b.last,
            b.last_argmax,
            b.last_topk,
            b.pending,
            db,
            cost,
            root_b,
            have_b,
            &tree_b,
            is_sampled_b,
            prior_b,
            next_pos_b,
            step_b.chooser,
            step_b.walk,
            delivered_b,
        );
        return (ra, rb);
    }

    let (vtree_a, vtree_b) = match (
        VerifyTree::from_parents(&tree_a.parents),
        VerifyTree::from_parents(&tree_b.parents),
    ) {
        (Ok(va), Ok(vb)) => (va, vb),
        (Err(ea), Err(eb)) => return (Err(backend_err(ea)), Err(backend_err(eb))),
        (Err(ea), Ok(_)) => {
            let rb = finish_gpu_slot_with_tree(
                model,
                argmax_out,
                ctx_size,
                b.slot_idx,
                b.slot,
                b.last,
                b.last_argmax,
                b.last_topk,
                b.pending,
                db,
                cost,
                root_b,
                have_b,
                &tree_b,
                is_sampled_b,
                prior_b,
                next_pos_b,
                step_b.chooser,
                step_b.walk,
                delivered_b,
            );
            return (Err(backend_err(ea)), rb);
        }
        (Ok(_), Err(eb)) => {
            let ra = finish_gpu_slot_with_tree(
                model,
                argmax_out,
                ctx_size,
                a.slot_idx,
                a.slot,
                a.last,
                a.last_argmax,
                a.last_topk,
                a.pending,
                da,
                cost,
                root_a,
                have_a,
                &tree_a,
                is_sampled_a,
                prior_a,
                next_pos_a,
                step_a.chooser,
                step_a.walk,
                delivered_a,
            );
            return (ra, Err(backend_err(eb)));
        }
    };

    let pair_readout = inkling_readout_for_choosers([step_a.chooser, step_b.chooser]);
    let pair_verify = match (&da.kind, &db.kind) {
        (
            SlotDraftKind::Gpu {
                drafter: drafter_a,
                taps: taps_a,
                ..
            },
            SlotDraftKind::Gpu {
                drafter: drafter_b,
                taps: taps_b,
                ..
            },
        ) => VerifyStep::begin_trees_pair_with_readout(
            model,
            a.slot,
            &tree_a.ids,
            Some(&vtree_a),
            Some(&drafter_a.cfg.tap_ids),
            Some(taps_a),
            b.slot,
            &tree_b.ids,
            Some(&vtree_b),
            Some(&drafter_b.cfg.tap_ids),
            Some(taps_b),
            pair_readout,
        ),
        _ => unreachable!(),
    };
    let (verify_a, verify_b) = match pair_verify {
        Ok(pair) => pair,
        Err(e) => {
            if !(a.slot.failed && b.slot.failed) {
                // Pre-encoding refusal on one slot left the peer intact: verify each slot solo so
                // the healthy peer is never aborted.
                let ra = finish_gpu_slot_with_tree(
                    model,
                    argmax_out,
                    ctx_size,
                    a.slot_idx,
                    a.slot,
                    a.last,
                    a.last_argmax,
                    a.last_topk,
                    a.pending,
                    da,
                    cost,
                    root_a,
                    have_a,
                    &tree_a,
                    is_sampled_a,
                    prior_a,
                    next_pos_a,
                    step_a.chooser,
                    step_a.walk,
                    delivered_a,
                );
                let rb = finish_gpu_slot_with_tree(
                    model,
                    argmax_out,
                    ctx_size,
                    b.slot_idx,
                    b.slot,
                    b.last,
                    b.last_argmax,
                    b.last_topk,
                    b.pending,
                    db,
                    cost,
                    root_b,
                    have_b,
                    &tree_b,
                    is_sampled_b,
                    prior_b,
                    next_pos_b,
                    step_b.chooser,
                    step_b.walk,
                    delivered_b,
                );
                return (ra, rb);
            }
            let err = backend_err(e);
            return (Err(CoreError::Backend(err.to_string())), Err(err));
        }
    };
    // Do not record paired 2-slot verify_ms into the shared single-slot CostTable (two unrelated
    // prompts activate ~2x distinct MoE experts and would skew single-slot row timings).

    let amortized_round_ms = 0.5 * round_t0.elapsed().as_secs_f64() * 1000.0;
    // Phase 1: CPU walk both slots independently (errors commit keep = 0 without poisoning peer).
    let walk_a = walk_verified_tree_cpu(
        model,
        argmax_out,
        a.slot,
        &mut da.accept_model,
        verify_a,
        &tree_a,
        is_sampled_a,
        prior_a,
        next_pos_a,
        step_a.chooser,
        step_a.walk,
        delivered_a,
    );
    let walk_b = walk_verified_tree_cpu(
        model,
        argmax_out,
        b.slot,
        &mut db.accept_model,
        verify_b,
        &tree_b,
        is_sampled_b,
        prior_b,
        next_pos_b,
        step_b.chooser,
        step_b.walk,
        delivered_b,
    );

    // Phase 2: Batch store commit + drafter ring append into ONE command buffer when both survived.
    match (walk_a, walk_b) {
        (Ok((ver_a, meta_a)), Ok((ver_b, meta_b))) => {
            let commit_t0 = Instant::now();
            let batch_res = {
                let (
                    SlotDraftKind::Gpu {
                        drafter: drafter_a,
                        ring: ring_a,
                        taps: taps_a,
                        ..
                    },
                    SlotDraftKind::Gpu {
                        drafter: drafter_b,
                        ring: ring_b,
                        taps: taps_b,
                        ..
                    },
                ) = (&mut da.kind, &mut db.kind)
                else {
                    unreachable!("checked SlotDraftKind::Gpu")
                };
                VerifyStep::commit_paths_with_rings_batch_async(
                    model,
                    [
                        BatchCommitRingIn {
                            step: ver_a,
                            slot: a.slot,
                            path: &meta_a.accepted_path,
                            ring: Some((drafter_a.as_ref(), ring_a, taps_a)),
                        },
                        BatchCommitRingIn {
                            step: ver_b,
                            slot: b.slot,
                            path: &meta_b.accepted_path,
                            ring: Some((drafter_b.as_ref(), ring_b, taps_b)),
                        },
                    ],
                )
                .map_err(backend_err)
            };
            match batch_res {
                Ok(Some(ticket)) => {
                    let amortized_commit_ms = 0.5 * commit_t0.elapsed().as_secs_f64() * 1000.0;
                    cost.record_commit(meta_a.accepted_path.len(), amortized_commit_ms);
                    cost.record_commit(meta_b.accepted_path.len(), amortized_commit_ms);
                    let shared = PendingCommit::new(ticket);
                    let ra = finalize_walked_tree_slot(
                        a.last,
                        a.last_argmax,
                        a.last_topk,
                        a.pending,
                        da,
                        shared.clone(),
                        meta_a,
                        amortized_round_ms,
                    );
                    let rb = finalize_walked_tree_slot(
                        b.last,
                        b.last_argmax,
                        b.last_topk,
                        b.pending,
                        db,
                        shared,
                        meta_b,
                        amortized_round_ms,
                    );
                    (Ok(ra), Ok(rb))
                }
                Ok(None) => unreachable!("2 items passed"),
                Err(e) => {
                    let msg = e.to_string();
                    (
                        Err(CoreError::Backend(msg.clone())),
                        Err(CoreError::Backend(msg)),
                    )
                }
            }
        }
        (Ok((ver_a, meta_a)), Err(eb)) => {
            let ra = commit_walked_tree_solo(
                model,
                a.slot,
                a.last,
                a.last_argmax,
                a.last_topk,
                a.pending,
                da,
                cost,
                ver_a,
                meta_a,
                amortized_round_ms,
            );
            (ra, Err(eb))
        }
        (Err(ea), Ok((ver_b, meta_b))) => {
            let rb = commit_walked_tree_solo(
                model,
                b.slot,
                b.last,
                b.last_argmax,
                b.last_topk,
                b.pending,
                db,
                cost,
                ver_b,
                meta_b,
                amortized_round_ms,
            );
            (Err(ea), rb)
        }
        (Err(ea), Err(eb)) => (Err(ea), Err(eb)),
    }
}

/// Batched N-slot walked decode step (`2..=64` active slots):
/// - Partitions slots into unarmed plain decoders (batched via `Model::decode_batch_with_topk`,
///   sharing one weight read across up to `MAX_BATCH_DECODE_ROWS = 64` slots), armed GPU-drafting
///   slots (batched via one `GpuDrafter::draft_lattices_batch_into_after` + one
///   `VerifyStep::begin_trees_batch` across `2..=32` slots sharing the `64`-row batch budget with
///   up to `8` verify rows/slot for `C <= 8`, or `N`-row tap-synced verify for `> 32` slots), and
///   any remaining singletons.
/// - Preserves 0-ULP bit-identity per slot when seeded (`EI-D8`) and exact lossless rejection
///   sampling when unseeded, with per-slot failure isolation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_walk_step_batch(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    ctxs: Vec<PairSlotCtx<'_>>,
    steps: Vec<WalkStep<'_>>,
    cost: &mut CostTable,
) -> Vec<Result<WalkOutcome, CoreError>> {
    let n = ctxs.len();
    debug_assert_eq!(n, steps.len());
    if n == 0 {
        return Vec::new();
    }
    let mut results: Vec<Option<Result<WalkOutcome, CoreError>>> = (0..n).map(|_| None).collect();

    let mut plain_group: Vec<(usize, PairSlotCtx<'_>, WalkStep<'_>)> = Vec::new();
    let mut gpu_group: Vec<(usize, PairSlotCtx<'_>, WalkStep<'_>)> = Vec::new();
    let mut solo_group: Vec<(usize, PairSlotCtx<'_>, WalkStep<'_>)> = Vec::new();

    for (orig_i, (c, st)) in ctxs.into_iter().zip(steps).enumerate() {
        let armed = c.draft.as_ref().is_some_and(|d| d.enabled) && st.draft;
        if !armed && c.pending.is_some() && u64::from(c.slot.len()) < ctx_size {
            plain_group.push((orig_i, c, st));
        } else if armed
            && c.draft.as_ref().is_some_and(|d| {
                d.gate.should_draft() && matches!(d.kind, SlotDraftKind::Gpu { .. })
            })
        {
            gpu_group.push((orig_i, c, st));
        } else {
            solo_group.push((orig_i, c, st));
        }
    }

    if plain_group.len() == 1 {
        solo_group.push(plain_group.pop().expect("len 1"));
    }
    if gpu_group.len() == 1 {
        solo_group.push(gpu_group.pop().expect("len 1"));
    }

    if plain_group.len() >= 2 {
        run_plain_batch_slots(model, argmax_out, ctx_size, plain_group, cost, &mut results);
    }
    if gpu_group.len() >= 2 {
        run_gpu_draft_batch_slots(model, argmax_out, ctx_size, gpu_group, cost, &mut results);
    }
    for (orig_i, c, st) in solo_group {
        results[orig_i] = Some(run_walk_step(
            model,
            argmax_out,
            ctx_size,
            c.slot_idx,
            c.slot,
            c.last,
            c.last_argmax,
            c.last_topk,
            c.pending,
            c.draft,
            cost,
            st,
        ));
    }

    results.into_iter().map(|r| r.expect("filled")).collect()
}

fn run_plain_batch_slots(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    group: Vec<(usize, PairSlotCtx<'_>, WalkStep<'_>)>,
    cost: &mut CostTable,
    results: &mut [Option<Result<WalkOutcome, CoreError>>],
) {
    let mut healthy: Vec<(usize, PairSlotCtx<'_>, WalkStep<'_>)> = Vec::with_capacity(group.len());
    for (orig_i, mut c, st) in group {
        if let Some(d) = c.draft.as_deref_mut()
            && let Err(e) = d.flush_commit(model.cx.backend().as_ref(), c.slot)
        {
            results[orig_i] = Some(Err(e));
            continue;
        }
        healthy.push((orig_i, c, st));
    }
    if healthy.len() <= 1 {
        for (orig_i, c, st) in healthy {
            results[orig_i] = Some(run_walk_step(
                model,
                argmax_out,
                ctx_size,
                c.slot_idx,
                c.slot,
                c.last,
                c.last_argmax,
                c.last_topk,
                c.pending,
                c.draft,
                cost,
                st,
            ));
        }
        return;
    }

    let ptoks: Vec<[u32; 1]> = healthy
        .iter_mut()
        .map(|(_, c, _)| [c.pending.take().expect("checked is_some")])
        .collect();

    let decode_res = {
        let mut items: Vec<BatchSlotIn<'_, '_, MetalBackend>> = healthy
            .iter_mut()
            .zip(ptoks.iter())
            .map(|((_, c, _), tok)| BatchSlotIn {
                slot: c.slot,
                ids: tok.as_slice(),
                tree: None,
                taps: None,
            })
            .collect();
        model.decode_batch_with_topk_stats(&mut items)
    };

    match decode_res {
        Ok(outs) => {
            for ((orig_i, c, st), mut out) in healthy.into_iter().zip(outs) {
                *c.last = Some(out.logits);
                *c.last_argmax = out.argmax.first().copied();
                *c.last_topk =
                    (out.topk_k > 0 && out.topk.len() >= out.topk_k as usize).then(|| {
                        out.topk.truncate(out.topk_k as usize);
                        TopkRow {
                            pairs: out.topk,
                            stats: out.stats.first().copied().map(to_chat_stats),
                        }
                    });
                let res = (|| -> Result<WalkOutcome, CoreError> {
                    let view = c.last.as_ref().ok_or(CoreError::NoLogits(c.slot_idx))?;
                    let row = InkRow::from_cached(
                        model,
                        view,
                        argmax_out,
                        *c.last_argmax,
                        c.last_topk.as_ref(),
                    );
                    let (tok, lp) = st.chooser.choose_with_logprob(st.pos, st.prior, &row)?;
                    let _ = st.walk.decided_with_logprob(tok, lp);
                    *c.pending = Some(tok);
                    Ok(WalkOutcome {
                        run: vec![tok],
                        spec: SpecStep::default(),
                    })
                })();
                results[orig_i] = Some(res);
            }
        }
        Err(e) => {
            if !healthy.iter().all(|(_, c, _)| c.slot.failed) {
                for ((orig_i, c, st), tok) in healthy.into_iter().zip(ptoks) {
                    *c.pending = Some(tok[0]);
                    results[orig_i] = Some(run_walk_step(
                        model,
                        argmax_out,
                        ctx_size,
                        c.slot_idx,
                        c.slot,
                        c.last,
                        c.last_argmax,
                        c.last_topk,
                        c.pending,
                        c.draft,
                        cost,
                        st,
                    ));
                }
            } else {
                let msg = e.to_string();
                for (orig_i, _, _) in healthy {
                    results[orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                }
            }
        }
    }
}

struct ReadyBatchSlot<'a, 'b> {
    orig_i: usize,
    ctx: PairSlotCtx<'a>,
    step: WalkStep<'b>,
    root: u32,
    have: u64,
    rem_budget: u32,
    prior_ext: Vec<u32>,
    next_pos: u64,
    delivered: Vec<u32>,
}

fn run_gpu_draft_batch_slots<'a, 'b>(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    group: Vec<(usize, PairSlotCtx<'a>, WalkStep<'b>)>,
    cost: &mut CostTable,
    results: &mut [Option<Result<WalkOutcome, CoreError>>],
) {
    let mut ready: Vec<ReadyBatchSlot<'a, 'b>> = Vec::with_capacity(group.len());
    for (orig_i, mut c, mut st) in group {
        match prep_pair_gpu_slot(model, argmax_out, ctx_size, &mut c, &mut st) {
            PairPrep::Done(r) => {
                results[orig_i] = Some(r);
            }
            PairPrep::Ready {
                root,
                have,
                rem_budget,
                prior_ext,
                next_pos,
                delivered,
            } => {
                ready.push(ReadyBatchSlot {
                    orig_i,
                    ctx: c,
                    step: st,
                    root,
                    have,
                    rem_budget,
                    prior_ext,
                    next_pos,
                    delivered,
                });
            }
        }
    }

    if ready.is_empty() {
        return;
    }
    if ready.len() == 1 {
        let r = ready.pop().expect("len 1");
        let d = r.ctx.draft.expect("checked gpu draft");
        results[r.orig_i] = Some(run_gpu_tree_round(
            model,
            argmax_out,
            ctx_size,
            r.ctx.slot_idx,
            r.ctx.slot,
            r.ctx.last,
            r.ctx.last_argmax,
            r.ctx.last_topk,
            r.ctx.pending,
            d,
            cost,
            r.root,
            r.have,
            r.rem_budget,
            r.prior_ext,
            r.next_pos,
            r.step.chooser,
            r.step.walk,
            r.delivered,
        ));
        return;
    }

    // When > MAX_BATCH_DECODE_ROWS / 2 (32) slots decode concurrently, each slot cannot get >= 2
    // rows inside the 64-row batch decode budget. Run one N-row batched 1-token verify with tap
    // capture + async ring append so all slots share a single weight read and stay ring-synced.
    if ready.len() > (MAX_BATCH_DECODE_ROWS as usize) / 2 {
        run_gpu_plain_tap_batch(model, argmax_out, ctx_size, ready, cost, results);
        return;
    }

    // Per-stream verify-width cap (`VCAP`): `2..=8 -> 8` rows/slot (`8 × 8 = 64`),
    // `9..=16 -> 7..=4`, `17..=32 -> 3..=2`, keeping each slot `<= MAX_DECODE_ROWS (16)` and
    // `Σ slot_cap <= MAX_BATCH_DECODE_ROWS (64)`.
    let k = ready.len();
    let slot_cap =
        vcap_for_streams(k, MAX_BATCH_DECODE_ROWS as usize).min(MAX_DECODE_ROWS as usize);

    let mut active: Vec<(ReadyBatchSlot<'a, 'b>, usize, usize)> = Vec::with_capacity(k);
    for r in ready {
        let max_rows = slot_cap.min((ctx_size - r.have) as usize);
        let max_depth = ((r.rem_budget - 1) as usize).min(max_rows.saturating_sub(1));
        if max_rows < 2 || max_depth == 0 {
            let d = r.ctx.draft.expect("checked gpu draft");
            results[r.orig_i] = Some(plain_step_from_root(
                model,
                argmax_out,
                ctx_size,
                r.ctx.slot_idx,
                r.ctx.slot,
                r.ctx.last,
                r.ctx.last_argmax,
                r.ctx.last_topk,
                r.ctx.pending,
                d,
                cost,
                r.root,
                &r.prior_ext,
                r.next_pos,
                r.step.chooser,
                r.step.walk,
                r.delivered,
            ));
        } else {
            active.push((r, max_rows, max_depth));
        }
    }

    if active.is_empty() {
        return;
    }
    if active.len() == 1 {
        let (r, _, _) = active.pop().expect("len 1");
        let d = r.ctx.draft.expect("checked gpu draft");
        results[r.orig_i] = Some(run_gpu_tree_round(
            model,
            argmax_out,
            ctx_size,
            r.ctx.slot_idx,
            r.ctx.slot,
            r.ctx.last,
            r.ctx.last_argmax,
            r.ctx.last_topk,
            r.ctx.pending,
            d,
            cost,
            r.root,
            r.have,
            r.rem_budget,
            r.prior_ext,
            r.next_pos,
            r.step.chooser,
            r.step.walk,
            r.delivered,
        ));
        return;
    }

    let n_act = active.len();
    let round_t0 = Instant::now();
    let bk = model.cx.backend().as_ref();

    // Sync lookup index and decide which slots skip the GPU drafter.
    let mut lookups: Vec<Option<LookupProposal>> = Vec::with_capacity(n_act);
    let mut skip_flags: Vec<bool> = Vec::with_capacity(n_act);
    let mut prev_commits: Vec<Option<PendingCommit>> = Vec::with_capacity(n_act);
    for (r, _, max_depth) in &mut active {
        let d = r.ctx.draft.as_deref_mut().expect("checked gpu draft");
        let lp = if r.prior_ext.last() == Some(&r.root) {
            d.lookup.sync_generated(&r.prior_ext);
            d.lookup.propose(*max_depth)
        } else {
            None
        };
        let skip = lp.as_ref().is_some_and(|p| {
            d.accept_model
                .can_skip_drafter(p.match_len, p.tokens.len(), *max_depth)
        });
        prev_commits.push(d.pending_commit.take());
        lookups.push(lp);
        skip_flags.push(skip);
    }

    let mut lattices: Vec<Option<DraftLattice>> = (0..n_act).map(|_| None).collect();
    let mut slot_errs: Vec<Option<CoreError>> = (0..n_act).map(|_| None).collect();

    // Wait on previous async commits for lookup-skipping slots.
    for i in 0..n_act {
        if skip_flags[i]
            && let Some(pc) = prev_commits[i].take()
            && let Err(e) = pc.wait(bk)
        {
            active[i].0.ctx.slot.failed = true;
            slot_errs[i] = Some(e);
        }
    }

    // Collect non-skipping slots whose previous shared commit has not already failed, and batch
    // their DFlash2 forwards into ONE GPU command buffer when they share the same `Arc<GpuDrafter>`.
    let mut draft_idxs: Vec<usize> = Vec::with_capacity(n_act);
    for i in 0..n_act {
        if skip_flags[i] {
            continue;
        }
        if let Some(pc) = &prev_commits[i]
            && let Err(e) = pc.check_result()
        {
            active[i].0.ctx.slot.failed = true;
            slot_errs[i] = Some(e);
            prev_commits[i] = None;
            continue;
        }
        draft_idxs.push(i);
    }
    let shared_drafter: Option<Arc<GpuDrafter<MetalBackend>>> = if draft_idxs.len() >= 2 {
        let first = match &active[draft_idxs[0]]
            .0
            .ctx
            .draft
            .as_ref()
            .expect("gpu")
            .kind
        {
            SlotDraftKind::Gpu { drafter, .. } => Arc::clone(drafter),
            SlotDraftKind::Host { .. } => unreachable!(),
        };
        let all_same = first.cfg.block_size <= 16
            && draft_idxs[1..].iter().all(|&i| {
                matches!(
                    &active[i].0.ctx.draft.as_ref().expect("gpu").kind,
                    SlotDraftKind::Gpu { drafter, .. } if Arc::ptr_eq(drafter, &first)
                )
            });
        all_same.then_some(first)
    } else {
        None
    };

    let mut fallback_solo_all = false;
    if let Some(drafter_shared) = shared_drafter {
        let target = InklingDraftTarget::from_drafter_cfg(model, &drafter_shared.cfg);
        let mut claimed_flags: Vec<bool> = Vec::with_capacity(draft_idxs.len());
        let batch_res = {
            let mut draft_ins: Vec<PairDraftIn<'_, MetalBackend>> =
                Vec::with_capacity(draft_idxs.len());
            for (i, (r, _, max_depth)) in active.iter_mut().enumerate() {
                if skip_flags[i] || slot_errs[i].is_some() {
                    continue;
                }
                let d = r.ctx.draft.as_deref_mut().expect("checked gpu draft");
                let SlotDraftKind::Gpu {
                    drafter,
                    ring,
                    bufs,
                    ..
                } = &mut d.kind
                else {
                    unreachable!()
                };
                let dm = (*max_depth)
                    .min(drafter.cfg.block_size.saturating_sub(1))
                    .min(bufs.max_m);
                let prev_t = prev_commits[i]
                    .as_ref()
                    .and_then(|pc| pc.take_ticket_for_overlap().ok().flatten());
                claimed_flags.push(prev_t.is_some());
                draft_ins.push(PairDraftIn {
                    ring,
                    bufs,
                    root: r.root,
                    anchor: r.have,
                    m: dm,
                    prev: prev_t,
                });
            }
            drafter_shared.draft_lattices_batch_into_after(&target, draft_ins)
        };
        match batch_res {
            Ok((lats, _wall_s, prev_results)) => {
                // Record every claimed shared ticket's outcome first so sibling clones observe it.
                for ((&i, &claimed), pr) in draft_idxs
                    .iter()
                    .zip(claimed_flags.iter())
                    .zip(prev_results.iter())
                {
                    if claimed && let Some(pc) = &prev_commits[i] {
                        pc.finish_overlap(pr);
                    }
                }
                for ((&i, lat), pr) in draft_idxs.iter().zip(lats).zip(prev_results) {
                    let eff = pr.map_err(backend_err).and_then(|()| {
                        prev_commits[i]
                            .as_ref()
                            .map(|pc| pc.check_result())
                            .unwrap_or(Ok(()))
                    });
                    match eff {
                        Ok(()) => lattices[i] = Some(lat),
                        Err(e) => {
                            active[i].0.ctx.slot.failed = true;
                            slot_errs[i] = Some(e);
                        }
                    }
                }
            }
            Err(ops::OpsError::Shape(_)) => {
                for (&i, &claimed) in draft_idxs.iter().zip(claimed_flags.iter()) {
                    if claimed && let Some(pc) = &prev_commits[i] {
                        pc.finish_overlap(&Ok(()));
                    }
                }
                fallback_solo_all = true;
            }
            Err(e) => {
                let msg = e.to_string();
                for (&i, &claimed) in draft_idxs.iter().zip(claimed_flags.iter()) {
                    if claimed && let Some(pc) = &prev_commits[i] {
                        pc.finish_overlap_err(msg.clone());
                    }
                }
                for &i in &draft_idxs {
                    active[i].0.ctx.slot.failed = true;
                    slot_errs[i] = Some(CoreError::Backend(msg.clone()));
                }
            }
        }
    } else {
        for &i in &draft_idxs {
            let (r, _, max_depth) = &mut active[i];
            let d = r.ctx.draft.as_deref_mut().expect("checked gpu draft");
            let SlotDraftKind::Gpu {
                drafter,
                ring,
                bufs,
                ..
            } = &mut d.kind
            else {
                unreachable!()
            };
            let dm = (*max_depth)
                .min(drafter.cfg.block_size.saturating_sub(1))
                .min(bufs.max_m);
            let target = InklingDraftTarget::from_drafter_cfg(model, &drafter.cfg);
            match draft_lattice_with_prev(
                drafter,
                &target,
                ring,
                bufs,
                r.root,
                r.have,
                dm,
                prev_commits[i].take(),
            ) {
                Ok((lat, wall_s)) => {
                    cost.record_draft(wall_s * 1000.0);
                    lattices[i] = Some(lat);
                }
                Err(err) => {
                    r.ctx.slot.failed = true;
                    slot_errs[i] = Some(err);
                }
            }
        }
    }

    if fallback_solo_all {
        for (r, _, _) in active {
            let d = r.ctx.draft.expect("checked gpu draft");
            results[r.orig_i] = Some(run_gpu_tree_round(
                model,
                argmax_out,
                ctx_size,
                r.ctx.slot_idx,
                r.ctx.slot,
                r.ctx.last,
                r.ctx.last_argmax,
                r.ctx.last_topk,
                r.ctx.pending,
                d,
                cost,
                r.root,
                r.have,
                r.rem_budget,
                r.prior_ext,
                r.next_pos,
                r.step.chooser,
                r.step.walk,
                r.delivered,
            ));
        }
        return;
    }

    // Build each healthy slot's DraftTree & VerifyTree.
    let mut ready_verify: Vec<(
        ReadyBatchSlot<'a, 'b>,
        DraftTree,
        VerifyTree,
        WalkSamplingMode,
    )> = Vec::with_capacity(n_act);

    for (((r, max_rows, max_depth), lat), (lp, err_opt)) in active
        .into_iter()
        .zip(lattices)
        .zip(lookups.into_iter().zip(slot_errs))
    {
        if let Some(err) = err_opt {
            results[r.orig_i] = Some(Err(err));
            continue;
        }
        let mut uniforms = [0.0_f64; 16];
        let (dt, walk_mode) = {
            let (sampling, wm) = build_tree_sampling(
                r.step.chooser,
                &r.prior_ext,
                r.next_pos,
                max_depth,
                &mut uniforms,
            );
            let d = r.ctx.draft.as_ref().expect("checked gpu draft");
            let tree_cost = d.cost_model.tree_cost_at(lat.is_some(), r.have);
            let dt = build_tree(
                r.root,
                lat.as_ref(),
                lp.as_ref(),
                max_rows,
                max_depth,
                &sampling,
                &d.accept_model,
                tree_cost,
                model.cfg.vocab as u32,
            );
            (dt, wm)
        };
        if dt.ids.len() <= 1 {
            let d = r.ctx.draft.expect("checked gpu draft");
            results[r.orig_i] = Some(plain_step_from_root(
                model,
                argmax_out,
                ctx_size,
                r.ctx.slot_idx,
                r.ctx.slot,
                r.ctx.last,
                r.ctx.last_argmax,
                r.ctx.last_topk,
                r.ctx.pending,
                d,
                cost,
                r.root,
                &r.prior_ext,
                r.next_pos,
                r.step.chooser,
                r.step.walk,
                r.delivered,
            ));
            continue;
        }
        match VerifyTree::from_parents(&dt.parents) {
            Ok(vt) => ready_verify.push((r, dt, vt, walk_mode)),
            Err(e) => {
                results[r.orig_i] = Some(Err(backend_err(e)));
            }
        }
    }

    if ready_verify.is_empty() {
        return;
    }
    if ready_verify.len() == 1 {
        let (r, dt, _, wm) = ready_verify.pop().expect("len 1");
        let d = r.ctx.draft.expect("checked gpu draft");
        results[r.orig_i] = Some(finish_gpu_slot_with_tree(
            model,
            argmax_out,
            ctx_size,
            r.ctx.slot_idx,
            r.ctx.slot,
            r.ctx.last,
            r.ctx.last_argmax,
            r.ctx.last_topk,
            r.ctx.pending,
            d,
            cost,
            r.root,
            r.have,
            &dt,
            wm,
            r.prior_ext,
            r.next_pos,
            r.step.chooser,
            r.step.walk,
            r.delivered,
        ));
        return;
    }

    // ONE batched target GPU verify pass across ALL ready slots (Σ tree_rows <= MAX_BATCH_DECODE_ROWS = 64).
    let batch_readout =
        inkling_readout_for_choosers(ready_verify.iter().map(|(r, ..)| r.step.chooser));
    let batch_verify = {
        let mut v_items: Vec<BatchVerifyIn<'_, MetalBackend>> =
            Vec::with_capacity(ready_verify.len());
        for (r, dt, vt, _) in &mut ready_verify {
            let d = r.ctx.draft.as_ref().expect("checked gpu draft");
            let SlotDraftKind::Gpu { drafter, taps, .. } = &d.kind else {
                unreachable!()
            };
            v_items.push(BatchVerifyIn {
                slot: r.ctx.slot,
                ids: &dt.ids,
                tree: Some(vt),
                tap_ids: Some(&drafter.cfg.tap_ids),
                tap_bufs: Some(taps),
            });
        }
        VerifyStep::begin_trees_batch_with_readout(model, &mut v_items, batch_readout)
    };

    let verifies = match batch_verify {
        Ok(vs) => vs,
        Err(e) => {
            if !ready_verify.iter().all(|(r, _, _, _)| r.ctx.slot.failed) {
                for (r, dt, _, wm) in ready_verify {
                    let d = r.ctx.draft.expect("checked gpu draft");
                    results[r.orig_i] = Some(finish_gpu_slot_with_tree(
                        model,
                        argmax_out,
                        ctx_size,
                        r.ctx.slot_idx,
                        r.ctx.slot,
                        r.ctx.last,
                        r.ctx.last_argmax,
                        r.ctx.last_topk,
                        r.ctx.pending,
                        d,
                        cost,
                        r.root,
                        r.have,
                        &dt,
                        wm,
                        r.prior_ext,
                        r.next_pos,
                        r.step.chooser,
                        r.step.walk,
                        r.delivered,
                    ));
                }
            } else {
                let msg = e.to_string();
                for (r, _, _, _) in ready_verify {
                    results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                }
            }
            return;
        }
    };

    let amortized_round_ms = round_t0.elapsed().as_secs_f64() * 1000.0 / (verifies.len() as f64);
    // Phase 1: CPU walk all healthy slots (any chooser error commits that slot with keep = 0 and
    // leaves healthy sibling slots untouched).
    let mut survived_slots: Vec<ReadyBatchSlot<'a, 'b>> = Vec::with_capacity(verifies.len());
    let mut survived_meta: Vec<WalkedTreeMeta> = Vec::with_capacity(verifies.len());
    let mut survived_verifies: Vec<VerifyStep<MetalBackend>> = Vec::with_capacity(verifies.len());

    for ((mut r, dt, _, wm), ver) in ready_verify.into_iter().zip(verifies) {
        let orig_i = r.orig_i;
        let prior_ext = std::mem::take(&mut r.prior_ext);
        let delivered = std::mem::take(&mut r.delivered);
        let walk_res = {
            let d = r.ctx.draft.as_deref_mut().expect("checked gpu draft");
            walk_verified_tree_cpu(
                model,
                argmax_out,
                r.ctx.slot,
                &mut d.accept_model,
                ver,
                &dt,
                wm,
                prior_ext,
                r.next_pos,
                r.step.chooser,
                r.step.walk,
                delivered,
            )
        };
        match walk_res {
            Ok((ver, meta)) => {
                survived_slots.push(r);
                survived_meta.push(meta);
                survived_verifies.push(ver);
            }
            Err(e) => {
                results[orig_i] = Some(Err(e));
            }
        }
    }

    // Phase 2: Submit ONE batched store commit + drafter `append_batch` across all surviving slots.
    if survived_slots.is_empty() {
        return;
    }
    if survived_slots.len() == 1 {
        let r = survived_slots.pop().expect("len 1");
        let meta = survived_meta.pop().expect("len 1");
        let ver = survived_verifies.pop().expect("len 1");
        let d = r.ctx.draft.expect("checked gpu draft");
        results[r.orig_i] = Some(commit_walked_tree_solo(
            model,
            r.ctx.slot,
            r.ctx.last,
            r.ctx.last_argmax,
            r.ctx.last_topk,
            r.ctx.pending,
            d,
            cost,
            ver,
            meta,
            amortized_round_ms,
        ));
        return;
    }

    let commit_t0 = Instant::now();
    let batch_res = {
        let mut commit_items: Vec<BatchCommitRingIn<'_, MetalBackend>> =
            Vec::with_capacity(survived_slots.len());
        for ((r, meta), ver) in survived_slots
            .iter_mut()
            .zip(survived_meta.iter())
            .zip(survived_verifies)
        {
            let d = r.ctx.draft.as_deref_mut().expect("checked gpu draft");
            let SlotDraftKind::Gpu {
                drafter,
                ring,
                taps,
                ..
            } = &mut d.kind
            else {
                unreachable!("checked SlotDraftKind::Gpu")
            };
            commit_items.push(BatchCommitRingIn {
                step: ver,
                slot: r.ctx.slot,
                path: &meta.accepted_path,
                ring: Some((&**drafter, ring, taps)),
            });
        }
        VerifyStep::commit_paths_with_rings_batch_async(model, commit_items).map_err(backend_err)
    };

    match batch_res {
        Ok(Some(ticket)) => {
            let amortized_commit_ms =
                commit_t0.elapsed().as_secs_f64() * 1000.0 / (survived_slots.len() as f64);
            let shared = PendingCommit::new(ticket);
            for (r, meta) in survived_slots.into_iter().zip(survived_meta) {
                cost.record_commit(meta.accepted_path.len(), amortized_commit_ms);
                let d = r.ctx.draft.expect("checked gpu draft");
                results[r.orig_i] = Some(Ok(finalize_walked_tree_slot(
                    r.ctx.last,
                    r.ctx.last_argmax,
                    r.ctx.last_topk,
                    r.ctx.pending,
                    d,
                    shared.clone(),
                    meta,
                    amortized_round_ms,
                )));
            }
        }
        Ok(None) => unreachable!("survived_slots is non-empty"),
        Err(e) => {
            let msg = e.to_string();
            for r in survived_slots {
                results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
            }
        }
    }
}

/// Batched 1-row-per-slot plain decode with tap capture + async drafter ring append for `9..=16`
/// concurrent slots (shares one target weight read while keeping every slot's `GpuRing` synced).
fn run_gpu_plain_tap_batch<'a, 'b>(
    model: &Model<MetalBackend>,
    argmax_out: &View<MetalBackend>,
    ctx_size: u64,
    ready: Vec<ReadyBatchSlot<'a, 'b>>,
    cost: &mut CostTable,
    results: &mut [Option<Result<WalkOutcome, CoreError>>],
) {
    let t0 = Instant::now();
    let bk = model.cx.backend().as_ref();
    let mut healthy: Vec<ReadyBatchSlot<'a, 'b>> = Vec::with_capacity(ready.len());
    for mut r in ready {
        if let Some(d) = r.ctx.draft.as_deref_mut()
            && let Err(e) = d.flush_commit(bk, r.ctx.slot)
        {
            results[r.orig_i] = Some(Err(e));
            continue;
        }
        healthy.push(r);
    }
    if healthy.is_empty() {
        return;
    }
    let root_slices: Vec<[u32; 1]> = healthy.iter().map(|r| [r.root]).collect();
    let plain_readout = inkling_readout_for_choosers(healthy.iter().map(|r| r.step.chooser));
    let batch_verify = {
        let mut v_items: Vec<BatchVerifyIn<'_, MetalBackend>> = Vec::with_capacity(healthy.len());
        for (r, root_arr) in healthy.iter_mut().zip(root_slices.iter()) {
            let d = r.ctx.draft.as_ref().expect("checked gpu draft");
            let SlotDraftKind::Gpu { drafter, taps, .. } = &d.kind else {
                unreachable!()
            };
            v_items.push(BatchVerifyIn {
                slot: r.ctx.slot,
                ids: root_arr.as_slice(),
                tree: None,
                tap_ids: Some(&drafter.cfg.tap_ids),
                tap_bufs: Some(taps),
            });
        }
        VerifyStep::begin_trees_batch_with_readout(model, &mut v_items, plain_readout)
    };
    let verifies = match batch_verify {
        Ok(vs) => vs,
        Err(e) => {
            if !healthy.iter().all(|r| r.ctx.slot.failed) {
                for r in healthy {
                    let d = r.ctx.draft.expect("checked gpu draft");
                    results[r.orig_i] = Some(plain_step_from_root(
                        model,
                        argmax_out,
                        ctx_size,
                        r.ctx.slot_idx,
                        r.ctx.slot,
                        r.ctx.last,
                        r.ctx.last_argmax,
                        r.ctx.last_topk,
                        r.ctx.pending,
                        d,
                        cost,
                        r.root,
                        &r.prior_ext,
                        r.next_pos,
                        r.step.chooser,
                        r.step.walk,
                        r.delivered,
                    ));
                }
            } else {
                let msg = e.to_string();
                for r in healthy {
                    results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
                }
            }
            return;
        }
    };
    let amortized_ms = t0.elapsed().as_secs_f64() * 1000.0 / (verifies.len() as f64);
    // Phase 1: CPU choose for every slot (any error commits keep = 0 without poisoning siblings).
    let mut survived_slots: Vec<ReadyBatchSlot<'a, 'b>> = Vec::with_capacity(verifies.len());
    let mut survived_toks: Vec<u32> = Vec::with_capacity(verifies.len());
    let mut survived_verifies: Vec<VerifyStep<MetalBackend>> = Vec::with_capacity(verifies.len());

    for (mut r, ver) in healthy.into_iter().zip(verifies) {
        let row_view = ver.row(0);
        let row = InkRow::from_verify(model, &row_view, argmax_out, &ver, 0);
        let (tok, lp) = match r
            .step
            .chooser
            .choose_with_logprob(r.next_pos, &r.prior_ext, &row)
        {
            Ok(v) => v,
            Err(e) => {
                let _ = ver.commit(model, r.ctx.slot, 0);
                results[r.orig_i] = Some(Err(e));
                continue;
            }
        };
        let _ = r.step.walk.decided_with_logprob(tok, lp);
        r.delivered.push(tok);
        survived_slots.push(r);
        survived_toks.push(tok);
        survived_verifies.push(ver);
    }

    if survived_slots.is_empty() {
        return;
    }

    // Phase 2: Submit ONE batched 1-row store commit + drafter `append_batch` across all survivors.
    const PATH_ONE: [u32; 1] = [0];
    let batch_res = {
        let mut commit_items: Vec<BatchCommitRingIn<'_, MetalBackend>> =
            Vec::with_capacity(survived_slots.len());
        for (r, ver) in survived_slots.iter_mut().zip(survived_verifies) {
            let d = r.ctx.draft.as_deref_mut().expect("checked gpu draft");
            let SlotDraftKind::Gpu {
                drafter,
                ring,
                taps,
                ..
            } = &mut d.kind
            else {
                unreachable!()
            };
            commit_items.push(BatchCommitRingIn {
                step: ver,
                slot: r.ctx.slot,
                path: &PATH_ONE,
                ring: Some((&**drafter, ring, taps)),
            });
        }
        VerifyStep::commit_paths_with_rings_batch_async(model, commit_items).map_err(backend_err)
    };

    match batch_res {
        Ok(Some(ticket)) => {
            let shared = PendingCommit::new(ticket);
            for (r, tok) in survived_slots.into_iter().zip(survived_toks) {
                let d = r.ctx.draft.expect("checked gpu draft");
                d.pending_commit = Some(shared.clone());
                *r.ctx.pending = Some(tok);
                *r.ctx.last = None;
                *r.ctx.last_argmax = None;
                *r.ctx.last_topk = None;
                d.gate.record_plain(amortized_ms);
                d.stats.plain_ticks = d.stats.plain_ticks.saturating_add(1);
                results[r.orig_i] = Some(Ok(WalkOutcome {
                    run: r.delivered,
                    spec: SpecStep {
                        plain_ticks: 1,
                        ..SpecStep::default()
                    },
                }));
            }
        }
        Ok(None) => unreachable!("survived_slots is non-empty"),
        Err(e) => {
            let msg = e.to_string();
            for r in survived_slots {
                results[r.orig_i] = Some(Err(CoreError::Backend(msg.clone())));
            }
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod batch_commit_safety_tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use dflash::config::{Pin, admit_config};
    use dflash::testkit::tiny::{config_json, random_tensors};
    use dflash::{DeviceWeights, DrafterWeightDtype, GpuDrafter, GpuRing, Kit as DfKit};
    use gpu_rt::{BufKind, Elem, ScratchPool, metal};
    use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
    use model_common::source::PlainTensor;
    use model_common::{Cx, WeightSource};
    use model_inkling2::model::ModelOpts;
    use model_inkling2::taps::target_facts;
    use model_inkling2::tentative::prefill_with_ring;
    use model_inkling2::twin::TextConfig;
    use model_inkling2::{Input, Logits};
    use ops::Ops;
    use safetensors_mmap::Shard;

    use super::*;
    use crate::seam::{Chooser, Walk};

    #[derive(Default)]
    struct FixtureSource {
        plains: HashMap<String, PlainTensor>,
    }

    impl WeightSource for FixtureSource {
        fn plain(&self, name: &str) -> Option<PlainTensor> {
            self.plains.get(name).cloned()
        }
    }

    fn load_tiny_inkling() -> (Arc<MetalBackend>, Model<MetalBackend>, View<MetalBackend>) {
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
                kv: Elem::BF16,
                ..ModelOpts::default()
            },
        )
        .unwrap();
        let argmax_out = View::new(b.alloc(4, BufKind::Scratch).unwrap(), Elem::U32, 1);
        (b, model, argmax_out)
    }

    fn tiny_drafter_i8(model: &Model<MetalBackend>, seed: u64) -> Arc<GpuDrafter<MetalBackend>> {
        let nv = model.visits.len() as u32;
        let tap_ids = vec![1, 5, 11, nv];
        let mask_id = (model.cfg.unpadded_vocab - 2) as u32;
        let facts = target_facts(&model.cfg, tap_ids, mask_id);
        let pin = Pin {
            name: "tiny-serve-batch-t2",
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
            .map(|(n, _, v)| (n, v))
            .collect();
        let w = DeviceWeights::upload_with_dtype(
            model.cx.backend().as_ref(),
            &cfg,
            DrafterWeightDtype::Int8,
            |n| std::borrow::Cow::Owned(gpu_rt::elem::host::u16_bytes(&bits[n])),
        )
        .unwrap();
        Arc::new(GpuDrafter::new(
            DfKit::new(Arc::clone(&model.cx.ops)),
            cfg,
            w,
        ))
    }

    struct GreedyChooser;
    impl Chooser for GreedyChooser {
        fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
            row.argmax()
        }
    }

    struct FailingChooser;
    impl Chooser for FailingChooser {
        fn choose(&self, _pos: u64, _prior: &[u32], _row: &dyn Row) -> Result<u32, CoreError> {
            Err(CoreError::ScriptedFailure("injected cpu walk error".into()))
        }
    }

    struct UnlimitedWalk {
        rem: u32,
    }
    impl Walk for UnlimitedWalk {
        fn remaining_budget(&self) -> u32 {
            self.rem
        }
        fn decided(&mut self, _id: u32) -> WalkNext {
            self.rem = self.rem.saturating_sub(1);
            if self.rem == 0 {
                WalkNext::Stop
            } else {
                WalkNext::Free
            }
        }
    }

    fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
        let mut out = vec![0u8; v.bytes() as usize];
        b.read(&v.buf, v.offset, &mut out).unwrap();
        out
    }

    fn ring_of(d: &SlotDraft) -> &GpuRing<MetalBackend> {
        match &d.kind {
            SlotDraftKind::Gpu { ring, .. } => ring,
            SlotDraftKind::Host { .. } => unreachable!(),
        }
    }

    #[test]
    fn pending_commit_shared_flush_and_overlap_safety() {
        let (b, model, _) = load_tiny_inkling();
        let drafter = tiny_drafter_i8(&model, 0x71CE_0001);
        let hidden = model.cfg.hidden as u32;

        // 1. Shared ticket awaited once across 4 slots via `flush_commit` (never double-waits).
        let ticket = b.commit(b.begin());
        let shared = PendingCommit::new(ticket);
        assert!(!shared.is_done());

        let mut slots: Vec<Slot<MetalBackend>> =
            (0..4).map(|_| model.new_slot(32).unwrap()).collect();
        let mut drafts: Vec<SlotDraft> = (0..4)
            .map(|_| {
                let mut d =
                    SlotDraft::new_gpu(Arc::clone(&drafter), hidden, 1, GateConfig::default())
                        .unwrap();
                d.pending_commit = Some(shared.clone());
                d
            })
            .collect();
        for i in 1..4 {
            assert!(
                drafts[0]
                    .pending_commit
                    .as_ref()
                    .unwrap()
                    .ptr_eq(drafts[i].pending_commit.as_ref().unwrap())
            );
        }

        drafts[0].flush_commit(b.as_ref(), &mut slots[0]).unwrap();
        assert!(shared.is_done());
        assert!(!slots[0].failed);
        for i in 1..4 {
            drafts[i].flush_commit(b.as_ref(), &mut slots[i]).unwrap();
            assert!(!slots[i].failed);
        }

        // 2. Overlap extraction hands the raw ticket to exactly ONE sibling and records outcome.
        let shared_ok = PendingCommit::new(b.commit(b.begin()));
        let clones: Vec<PendingCommit> = (0..4).map(|_| shared_ok.clone()).collect();
        let t0 = clones[0].take_ticket_for_overlap().unwrap();
        assert!(t0.is_some());
        for c in &clones[1..] {
            assert!(c.take_ticket_for_overlap().unwrap().is_none());
        }
        b.wait(t0.unwrap()).unwrap();
        clones[0].finish_overlap(&Ok(()));
        assert!(clones.iter().all(|c| c.is_done()));
        assert!(clones.iter().all(|c| c.check_result().is_ok()));

        // 3. Recorded overlap failure propagates to every sibling without double-waiting.
        let shared_err = PendingCommit::new(b.commit(b.begin()));
        let e0 = shared_err.clone();
        let e1 = shared_err.clone();
        let raw = e0.take_ticket_for_overlap().unwrap().unwrap();
        b.wait(raw).unwrap();
        e0.finish_overlap_err("simulated gpu fault".into());
        assert!(e0.check_result().is_err());
        assert!(e1.check_result().is_err());
        assert!(e1.take_ticket_for_overlap().is_err());
        drafts[1].pending_commit = Some(e1);
        assert!(drafts[1].flush_commit(b.as_ref(), &mut slots[1]).is_err());
        assert!(slots[1].failed);
    }

    #[test]
    fn batched_tree_and_plain_tap_commit_isolates_cpu_error_and_matches_solo() {
        let (b, model, argmax_out) = load_tiny_inkling();
        let drafter = tiny_drafter_i8(&model, 0xB15_5E8E);
        let hidden = model.cfg.hidden as u32;
        let ctx_size = 64u64;

        let prompts: [Vec<u32>; 4] = [
            vec![1, 4, 7, 10],
            vec![2, 5, 8, 11, 14],
            vec![3, 6, 9, 12],
            vec![5, 9, 13, 17, 21, 25],
        ];
        let greedy = GreedyChooser;
        let failing = FailingChooser;

        // Build identical batch + solo states (prefilled with initial ring + pending root token).
        let make_state = |prompt: &[u32]| {
            let mut slot = model.new_slot(ctx_size as u32).unwrap();
            let mut draft =
                SlotDraft::new_gpu(Arc::clone(&drafter), hidden, 1, GateConfig::default()).unwrap();
            draft.always_draft = true;
            draft.on_begin(prompt, 0, None).unwrap();
            let SlotDraftKind::Gpu {
                drafter: d, ring, ..
            } = &mut draft.kind
            else {
                unreachable!()
            };
            let logits = prefill_with_ring(
                &model,
                &mut slot,
                &Input::text(prompt),
                Logits::Last,
                d,
                ring,
            )
            .unwrap()
            .unwrap();
            let first_tok = InkRow::from_cached(&model, &logits, &argmax_out, None, None)
                .argmax()
                .unwrap();
            (
                slot,
                draft,
                None::<View<MetalBackend>>,
                None::<u32>,
                None::<TopkRow>,
                Some(first_tok),
                prompt.to_vec(),
                prompt.len() as u64,
            )
        };

        // --- Part A: `run_walk_step_batch` (`run_gpu_tree_batch`) with slot 2 failing on CPU ---
        let mut b_states: Vec<_> = prompts.iter().map(|p| make_state(p)).collect();
        let mut s_states: Vec<_> = prompts.iter().map(|p| make_state(p)).collect();
        let mut cost_b = CostTable::default();
        let mut cost_s = CostTable::default();
        let slot2_len_before = b_states[2].0.len();
        let slot2_ring_before = (
            ring_of(&b_states[2].1).base(),
            ring_of(&b_states[2].1).len(),
        );

        // Round 1: slot 2 injects a CPU chooser error; slots 0, 1, 3 must succeed and share ONE ticket!
        let mut b_walks: Vec<UnlimitedWalk> = (0..4).map(|_| UnlimitedWalk { rem: 16 }).collect();
        let b_res1 = {
            let mut ctxs = Vec::with_capacity(4);
            let mut steps = Vec::with_capacity(4);
            for (i, ((slot, draft, last, la, lt, pend, prior, pos), w)) in
                b_states.iter_mut().zip(b_walks.iter_mut()).enumerate()
            {
                ctxs.push(PairSlotCtx {
                    slot_idx: i,
                    slot,
                    last,
                    last_argmax: la,
                    last_topk: lt,
                    pending: pend,
                    draft: Some(draft),
                });
                let chooser: &dyn Chooser = if i == 2 { &failing } else { &greedy };
                steps.push(WalkStep {
                    prior: prior.as_slice(),
                    pos: *pos,
                    draft: true,
                    chooser,
                    walk: w,
                });
            }
            run_walk_step_batch(&model, &argmax_out, ctx_size, ctxs, steps, &mut cost_b)
        };
        assert!(b_res1[2].is_err(), "slot 2 must report injected CPU error");
        assert!(
            !b_states[2].0.failed,
            "CPU walk error must commit keep=0 cleanly without marking slot failed"
        );
        assert_eq!(b_states[2].0.len(), slot2_len_before);
        assert_eq!(
            (
                ring_of(&b_states[2].1).base(),
                ring_of(&b_states[2].1).len()
            ),
            slot2_ring_before
        );

        // Healthy slots 0, 1, 3 must all succeed and share ONE PendingCommit!
        let pc0 = b_states[0]
            .1
            .pending_commit
            .as_ref()
            .expect("slot 0 pending commit");
        assert!(pc0.ptr_eq(b_states[1].1.pending_commit.as_ref().unwrap()));
        assert!(pc0.ptr_eq(b_states[3].1.pending_commit.as_ref().unwrap()));

        // Compare Round 1 + Round 2 tokens and ring bytes against solo `run_walk_step` on slots 0, 1, 3.
        for i in [0usize, 1, 3] {
            let out_b = b_res1[i].as_ref().expect("healthy slot ok");
            b_states[i].6.extend_from_slice(&out_b.run);
            b_states[i].7 += out_b.run.len() as u64;

            let (slot, draft, last, la, lt, pend, prior, pos) = &mut s_states[i];
            let mut sw = UnlimitedWalk { rem: 16 };
            let out_s = run_walk_step(
                &model,
                &argmax_out,
                ctx_size,
                i,
                slot,
                last,
                la,
                lt,
                pend,
                Some(draft),
                &mut cost_s,
                WalkStep {
                    prior: prior.as_slice(),
                    pos: *pos,
                    draft: true,
                    chooser: &greedy,
                    walk: &mut sw,
                },
            )
            .unwrap();
            assert_eq!(out_b.run, out_s.run, "round 1 slot {i} tokens mismatch");
            prior.extend_from_slice(&out_s.run);
            *pos += out_s.run.len() as u64;
        }

        // Round 2 on surviving slots 0, 1, 3 (exercises shared PendingCommit overlap across rounds!).
        let b_res2 = {
            let mut ctxs = Vec::with_capacity(3);
            let mut steps = Vec::with_capacity(3);
            for (i, ((slot, draft, last, la, lt, pend, prior, pos), w)) in
                b_states.iter_mut().zip(b_walks.iter_mut()).enumerate()
            {
                if i == 2 {
                    continue;
                }
                ctxs.push(PairSlotCtx {
                    slot_idx: i,
                    slot,
                    last,
                    last_argmax: la,
                    last_topk: lt,
                    pending: pend,
                    draft: Some(draft),
                });
                steps.push(WalkStep {
                    prior: prior.as_slice(),
                    pos: *pos,
                    draft: true,
                    chooser: &greedy,
                    walk: w,
                });
            }
            run_walk_step_batch(&model, &argmax_out, ctx_size, ctxs, steps, &mut cost_b)
        };
        for (bi, si) in [0usize, 1, 3].into_iter().enumerate() {
            let out_b = b_res2[bi].as_ref().expect("round 2 ok");
            let (slot, draft, last, la, lt, pend, prior, pos) = &mut s_states[si];
            let mut sw = UnlimitedWalk { rem: 16 };
            let out_s = run_walk_step(
                &model,
                &argmax_out,
                ctx_size,
                si,
                slot,
                last,
                la,
                lt,
                pend,
                Some(draft),
                &mut cost_s,
                WalkStep {
                    prior: prior.as_slice(),
                    pos: *pos,
                    draft: true,
                    chooser: &greedy,
                    walk: &mut sw,
                },
            )
            .unwrap();
            assert_eq!(out_b.run, out_s.run, "round 2 slot {si} tokens mismatch");

            let (bslot, bdraft, ..) = &mut b_states[si];
            bdraft.flush_commit(b.as_ref(), bslot).unwrap();
            draft.flush_commit(b.as_ref(), slot).unwrap();
            let rb = ring_of(bdraft);
            let rs = ring_of(draft);
            assert_eq!((rb.base(), rb.len()), (rs.base(), rs.len()));
            for li in 0..drafter.cfg.num_layers {
                assert_eq!(
                    read_bytes(b.as_ref(), &rb.k(li)),
                    read_bytes(b.as_ref(), &rs.k(li)),
                    "tree batch slot {si} layer {li} ring.k mismatch"
                );
                assert_eq!(
                    read_bytes(b.as_ref(), &rb.v(li)),
                    read_bytes(b.as_ref(), &rs.v(li)),
                    "tree batch slot {si} layer {li} ring.v mismatch"
                );
            }
        }

        // --- Part B: `run_gpu_plain_tap_batch` with slot 1 failing on CPU ---
        let mut pb_states: Vec<_> = prompts.iter().map(|p| make_state(p)).collect();
        let mut ps_states: Vec<_> = prompts.iter().map(|p| make_state(p)).collect();
        let mut p_walks: Vec<UnlimitedWalk> = (0..4).map(|_| UnlimitedWalk { rem: 8 }).collect();
        let mut p_results: Vec<Option<Result<WalkOutcome, CoreError>>> =
            (0..4).map(|_| None).collect();
        {
            let mut ready = Vec::with_capacity(4);
            for (i, ((slot, draft, last, la, lt, pend, prior, pos), w)) in
                pb_states.iter_mut().zip(p_walks.iter_mut()).enumerate()
            {
                let root = pend.take().unwrap();
                let have = u64::from(slot.len());
                let chooser: &dyn Chooser = if i == 1 { &failing } else { &greedy };
                ready.push(ReadyBatchSlot {
                    orig_i: i,
                    ctx: PairSlotCtx {
                        slot_idx: i,
                        slot,
                        last,
                        last_argmax: la,
                        last_topk: lt,
                        pending: pend,
                        draft: Some(draft),
                    },
                    step: WalkStep {
                        prior: prior.as_slice(),
                        pos: *pos,
                        draft: true,
                        chooser,
                        walk: w,
                    },
                    root,
                    have,
                    rem_budget: 8,
                    prior_ext: prior.clone(),
                    next_pos: *pos,
                    delivered: Vec::new(),
                });
            }
            run_gpu_plain_tap_batch(
                &model,
                &argmax_out,
                ctx_size,
                ready,
                &mut cost_b,
                &mut p_results,
            );
        }
        assert!(p_results[1].as_ref().unwrap().is_err());
        assert!(!pb_states[1].0.failed);
        let ppc0 = pb_states[0]
            .1
            .pending_commit
            .as_ref()
            .expect("plain tap slot 0 pending commit");
        assert!(ppc0.ptr_eq(pb_states[2].1.pending_commit.as_ref().unwrap()));
        assert!(ppc0.ptr_eq(pb_states[3].1.pending_commit.as_ref().unwrap()));

        for i in [0usize, 2, 3] {
            let out_b = p_results[i].as_ref().unwrap().as_ref().unwrap();
            let (slot, draft, last, la, lt, pend, prior, pos) = &mut ps_states[i];
            let root = pend.take().unwrap();
            let mut sw = UnlimitedWalk { rem: 8 };
            let out_s = plain_step_from_root(
                &model,
                &argmax_out,
                ctx_size,
                i,
                slot,
                last,
                la,
                lt,
                pend,
                draft,
                &mut cost_s,
                root,
                prior,
                *pos,
                &greedy,
                &mut sw,
                Vec::new(),
            )
            .unwrap();
            assert_eq!(
                out_b.run, out_s.run,
                "plain tap batch slot {i} tokens mismatch"
            );
            let (bslot, bdraft, ..) = &mut pb_states[i];
            bdraft.flush_commit(b.as_ref(), bslot).unwrap();
            draft.flush_commit(b.as_ref(), slot).unwrap();
            let rb = ring_of(bdraft);
            let rs = ring_of(draft);
            assert_eq!((rb.base(), rb.len()), (rs.base(), rs.len()));
            for li in 0..drafter.cfg.num_layers {
                assert_eq!(
                    read_bytes(b.as_ref(), &rb.k(li)),
                    read_bytes(b.as_ref(), &rs.k(li)),
                    "plain tap batch slot {i} layer {li} ring.k mismatch"
                );
                assert_eq!(
                    read_bytes(b.as_ref(), &rb.v(li)),
                    read_bytes(b.as_ref(), &rs.v(li)),
                    "plain tap batch slot {i} layer {li} ring.v mismatch"
                );
            }
        }
    }
}
