//! `InklingCore`: the serving core seam over the Inkling 2 Mini HR-NAX model.
//!
//! One request per slot and a decided token is fed lazily, at the next decision:
//! the row a turn chooses from is always the last forward's, and the token that ends a turn is never computed.
//!
//! In-slot prefix reuse (§6.3, EI-D3): each slot keeps checkpoints ([`model_inkling2::ckpt`]) taken while prefilling,
//! one every `grid` tokens and one at the end of each prompt, the newest `keep`, and a [`Ledger`] of the prompt ids its
//! kept rows hold. [`Core::begin`] restores the newest checkpoint inside the common prefix (leaving at least one
//! prompt token to prefill) and returns its position; only prefill-written rows are reused, so a request answered after
//! a hit returns the ids and logits bytes of the same request cold (rule X1). Decode rows are never kept: a cut `Run`
//! followed by `Keep::Prefix` keeps nothing past the last prefill checkpoint, which lies at or before the last
//! delivered token.
//!
//! Speculative decoding (T20, §9): when a [`dflash::GpuDrafter`] (or test [`dflash::ChainSource`])
//! is attached, each slot holds a [`crate::draft_round::SlotDraft`] (active drafter ring, saved
//! checkpoint rings parallel to `ckpts`, reusable tap buffers, per-request [`dflash::Gate`]).
//! Prefill captures taps for the ring and checkpoints snapshot the ring alongside the target's
//! rings and tails. [`Core::decode_walk`] runs [`crate::draft_round::run_walk_step`].
//!
//! Vision (T15, §8): [`Core::begin_with_media`] validates image spans and hashes against the prefix
//! ledger before restoring checkpoints, and [`Core::media`] encodes un-reused images through the
//! vision tower into `RowPatch`es applied during [`Core::prefill`].

use std::sync::Arc;
use std::time::Instant;

use dflash::{ChainSource, CostModel, CostTable, GateConfig, GateState, GpuDrafter, PairDraftIn};
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, View};
use model_common::ModelError;
use model_inkling2::ckpt::{self, Ckpts, ImageSpan, Ledger, Policy};
use model_inkling2::store::{SHARED_PREFIX_MIN_TOKENS, SharedPrefix, SharedPrefixBank};
use model_inkling2::taps::InklingDraftTarget;
use model_inkling2::tentative::{VerifyStep, prefill_with_ring, prefill_with_ring_keep};
use model_inkling2::tree::VerifyTree;
use model_inkling2::vision::{self, Rgb, Tiles, VisionScratch, VisionTower};
use model_inkling2::{Input, Logits, Model, RowPatch, Slot};

use crate::draft_round::{self, InkRow, PairSlotCtx, RequestSpecStats, SlotDraft, SlotDraftKind};
use crate::inkling_prefix_disk::{
    FileKind, InklingDiskTier, RestorePart, Restored, encode_ckpt_file,
};
use crate::seam::{
    Core, CoreError, CoreInfo, IdleWork, Keep, MediaItem, Run, Step, WalkOutcome, WalkStep,
};

/// Prompt rows per prefill chunk (§10 item 2; the model's limit).
pub const CHUNK: u32 = 2048;

/// Idle-time decay step (seconds) for depth-weighted RAM slot eviction in `choose_slot`.
pub const SLOT_EVICTION_DECAY_SECS: u64 = 30;

/// Monotonic clock source for RAM slot idle-time decay in `choose_slot` (injectable for tests).
pub type SlotClock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// Depth-weighted eviction score for a warm RAM slot holding `held` cached tokens that has been
/// idle for `idle_secs` seconds. Lowest score is evicted first:
/// `score = held / (1 + idle_secs / 30)`.
///
/// - Protects deep sessions against short-prompt bursts (`422K` idle `10s` = `422_000` vs
///   `1.2K` idle `1s` = `1_200`).
/// - Reduces strictly to pure LRU among equal-depth slots when tie-broken by `last_used`.
/// - Lets long-idle deep slots yield gracefully to fresh deep slots (`422K` idle `600s` = `20_095`
///   vs `100K` idle `1s` = `100_000`).
pub fn slot_eviction_score(held: u32, idle_secs: u64) -> u64 {
    u64::from(held) / 1u64.saturating_add(idle_secs / SLOT_EVICTION_DECAY_SECS)
}

/// One encoded image held for a slot's active prefill.
struct EncodedMedia {
    span: ImageSpan,
    /// F32 `[tokens][hidden]` rows from [`VisionTower::encode`]; `None` when the image lies
    /// completely inside the reused prefix (`span.first + span.len <= reused`).
    rows: Option<View<MetalBackend>>,
}

struct VisionState {
    tower: VisionTower<MetalBackend>,
    scratch: VisionScratch<MetalBackend>,
}

struct InkSlot {
    slot: Slot<MetalBackend>,
    /// The head's row from the last forward (what the next decision chooses from), F32 `[1][vocab]`.
    last: Option<View<MetalBackend>>,
    /// Precomputed GPU argmax of `last` (avoids an extra GPU round-trip on greedy steps, T21).
    last_argmax: Option<u32>,
    /// Precomputed GPU top-k `(id, logit)` pairs + tail stats of `last` (`512 + 12 B` readback for sampled decode).
    last_topk: Option<crate::draft_round::TopkRow>,
    /// The token decided last and not yet fed to the model.
    pending: Option<u32>,
    /// A request holds the slot (between `begin` and `end`).
    active: bool,
    ledger: Ledger,
    ckpts: Ckpts<MetalBackend>,
    /// Per-slot speculative drafter state (None when no drafter is loaded / `--no-drafter`).
    draft: Option<SlotDraft>,
    /// The request's encoded images, held between `media` and the final prefill chunk.
    media: Vec<EncodedMedia>,
    /// Monotonic recency stamp (`0` when empty/wiped); drives LRU tie-breaking in `choose_slot`.
    last_used: u64,
    /// Monotonic timestamp of the slot's last activity (`None` when empty/wiped); drives
    /// idle-time decay in depth-weighted `choose_slot` eviction.
    last_used_at: Option<Instant>,
    /// Active request's early anchor boundary (first `anchor_token` index in `prompt`), if any.
    anchor_pos: Option<u32>,
    /// Total prompt token length passed to `begin` for the active request (`None` when idle).
    prompt_len: Option<u64>,
    /// Store length at the end of the current/last request's prefill (`0` when empty/wiped).
    last_prefill_end: u32,
    /// Decided tokens of the active request (populated only when `reuse_decode_prefix` is enabled).
    decoded_ids: Vec<u32>,
    /// Number of leading entries of `decoded_ids` already appended to `ledger`.
    decoded_ledger_len: usize,
    /// Mid-decode thinking-block checkpoint state (used when `reuse_decode_prefix` + `thinking_tokens` are set).
    saw_thinking: bool,
    thinking_end_pos: Option<u32>,
    saved_thinking_ckpt: bool,
}

/// The Inkling 2 core: the loaded text model, optional vision tower, optional drafter, and slots, on the engine thread.
pub struct InklingCore {
    model: Model<MetalBackend>,
    vision: Option<VisionState>,
    slots: Vec<InkSlot>,
    argmax_out: View<MetalBackend>,
    info: CoreInfo,
    policy: Policy,
    has_drafter: bool,
    cost: CostTable,
    /// Monotonic counter incremented on slot activity for LRU tie-breaking in `choose_slot`.
    clock: u64,
    /// Optional monotonic clock override for deterministic idle-decay tests (`None` uses `Instant::now`).
    clock_now: Option<SlotClock>,
    /// Boundary token id (e.g. `<|message_user|>`) before which a pinned early anchor checkpoint is saved.
    anchor_token: Option<u32>,
    /// Checkpoint and reuse decoded token rows across turns (`false` by default in
    /// `InklingCore::new` to preserve strict 0-ULP X1; `--serve` enables it by default).
    reuse_decode_prefix: bool,
    /// Optional `(thinking_open_id, end_message_id)` for mid-decode checkpointing right after thinking closes.
    thinking_tokens: Option<(u32, u32)>,
    /// Optional disk prefix cache tier (`--prefix-cache-disk`, HR-NAX F6).
    disk: Option<InklingDiskTier>,
    /// Weak-referenced pool of immutable `[0..P)` full-KV prefixes shared across forked slots.
    shared_prefixes: SharedPrefixBank<MetalBackend, [u8; 32]>,
    /// Minimum prefix length (tokens) required to promote a cross-slot fork into `shared_prefixes`.
    shared_prefix_min: u32,
}

fn backend_err(e: impl std::fmt::Display) -> CoreError {
    CoreError::Backend(e.to_string())
}

fn shared_prefix_digest(elem: Elem, at: u32, prefix_ids: &[u32], spans: &[ImageSpan]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"IKSPv1");
    h.update([elem.size() as u8, if elem == Elem::U8 { 1 } else { 0 }]);
    h.update(at.to_le_bytes());
    h.update((prefix_ids.len() as u64).to_le_bytes());
    for &id in prefix_ids {
        h.update(id.to_le_bytes());
    }
    let mut active_spans: Vec<&ImageSpan> =
        spans.iter().filter(|sp| sp.first < u64::from(at)).collect();
    active_spans.sort_by_key(|sp| sp.first);
    h.update((active_spans.len() as u64).to_le_bytes());
    for sp in active_spans {
        h.update(sp.first.to_le_bytes());
        h.update(sp.len.to_le_bytes());
        match sp.hash {
            Some(digest) => {
                h.update([1u8]);
                h.update(digest);
            }
            None => h.update([0u8]),
        }
    }
    h.finalize().into()
}

impl InklingCore {
    /// Allocates every slot's state for `ctx_size` tokens and its checkpoints ([`Policy::for_kv`]:
    /// one every 8,192 prefilled tokens, keeping 12 for compact `<= 16`-bit KV or 6 for `F32` KV).
    /// An allocation above the device limit fails here.
    pub fn new(
        model: Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
    ) -> Result<Self, ModelError> {
        let policy = Policy::for_kv(model.opts.kv);
        Self::with_policy(model, ctx_size, slots, defined_vocab, stop_ids, policy)
    }

    /// [`InklingCore::new`] with an explicit checkpoint policy (tests use a small grid).
    pub fn with_policy(
        model: Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        policy: Policy,
    ) -> Result<Self, ModelError> {
        Self::build(
            model,
            ctx_size,
            slots,
            defined_vocab,
            stop_ids,
            policy,
            None,
        )
    }

    /// [`InklingCore::with_policy`] with a loaded [`dflash::GpuDrafter`].
    /// Allocates one active drafter ring, `policy.keep` checkpoint rings, and reusable tap buffers
    /// per slot.
    pub fn with_drafter(
        model: Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        policy: Policy,
        drafter: Arc<GpuDrafter<MetalBackend>>,
    ) -> Result<Self, ModelError> {
        let hidden = model.cfg.hidden as u32;
        let mut drafts = Vec::with_capacity(slots);
        for _ in 0..slots {
            drafts.push(SlotDraft::new_gpu(
                Arc::clone(&drafter),
                hidden,
                policy.keep,
                GateConfig::inkling_default(),
            )?);
        }
        Self::build(
            model,
            ctx_size,
            slots,
            defined_vocab,
            stop_ids,
            policy,
            Some(drafts),
        )
    }

    /// [`InklingCore::with_policy`] with one host [`dflash::ChainSource`] per slot (for scripted,
    /// oracle, and random exactness tests without drafter weights).
    pub fn with_chain_sources(
        model: Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        policy: Policy,
        sources: Vec<Box<dyn ChainSource>>,
    ) -> Result<Self, ModelError> {
        if sources.len() != slots {
            return Err(ModelError::Shape(format!(
                "expected {slots} chain sources, got {}",
                sources.len()
            )));
        }
        let drafts: Vec<SlotDraft> = sources
            .into_iter()
            .map(|s| SlotDraft::new_host(s, GateConfig::default()))
            .collect();
        Self::build(
            model,
            ctx_size,
            slots,
            defined_vocab,
            stop_ids,
            policy,
            Some(drafts),
        )
    }

    fn build(
        model: Model<MetalBackend>,
        ctx_size: u64,
        slots: usize,
        defined_vocab: u32,
        stop_ids: Vec<u32>,
        policy: Policy,
        drafts: Option<Vec<SlotDraft>>,
    ) -> Result<Self, ModelError> {
        let cap = u32::try_from(ctx_size)
            .map_err(|_| ModelError::Shape(format!("context of {ctx_size} tokens")))?;
        if policy.grid == 0 {
            return Err(ModelError::Shape("checkpoint grid 0".into()));
        }
        let has_drafter = drafts.is_some();
        let mut draft_iter = drafts.into_iter().flatten();
        let b = model.cx.backend().clone();
        let mut s = Vec::with_capacity(slots);
        for _ in 0..slots {
            let slot = model.new_slot(cap)?;
            let ckpts = Ckpts::new(b.as_ref(), &slot.store, policy)?;
            s.push(InkSlot {
                slot,
                last: None,
                last_argmax: None,
                last_topk: None,
                pending: None,
                active: false,
                ledger: Ledger::default(),
                ckpts,
                draft: draft_iter.next(),
                media: Vec::new(),
                last_used: 0,
                last_used_at: None,
                anchor_pos: None,
                prompt_len: None,
                last_prefill_end: 0,
                decoded_ids: Vec::new(),
                decoded_ledger_len: 0,
                saw_thinking: false,
                thinking_end_pos: None,
                saved_thinking_ckpt: false,
            });
        }
        let argmax_out = View::new(b.alloc(4, BufKind::Scratch)?, Elem::U32, 1);
        let info = CoreInfo {
            vocab_rows: model.cfg.unpadded_vocab as u32,
            defined_vocab,
            ctx_size,
            slots,
            chunk: CHUNK,
            stop_ids,
        };
        let shared_cap = s.first().map_or(0, |first| {
            model_inkling2::bill::shared_prefix_cap_bytes(first.slot.store.spec(), slots as u64)
        });
        Ok(Self {
            model,
            vision: None,
            slots: s,
            argmax_out,
            info,
            policy,
            has_drafter,
            cost: CostTable::default(),
            clock: 0,
            clock_now: None,
            anchor_token: None,
            reuse_decode_prefix: false,
            thinking_tokens: None,
            disk: None,
            shared_prefixes: SharedPrefixBank::new((shared_cap > 0).then_some(shared_cap)),
            shared_prefix_min: SHARED_PREFIX_MIN_TOKENS,
        })
    }

    /// Attach a vision tower and its pre-allocated fixed workspace.
    pub fn with_vision(
        mut self,
        tower: VisionTower<MetalBackend>,
        scratch: VisionScratch<MetalBackend>,
    ) -> Result<Self, ModelError> {
        if tower.cfg.text_hidden_size as usize != self.model.cfg.hidden {
            return Err(ModelError::Shape(format!(
                "vision projector output {} != text hidden {}",
                tower.cfg.text_hidden_size, self.model.cfg.hidden
            )));
        }
        self.vision = Some(VisionState { tower, scratch });
        Ok(self)
    }

    /// Attach a vision tower with a workspace sized for the maximal 4096 × 4096 image (§8.4).
    pub fn with_vision_for_max_image(
        self,
        tower: VisionTower<MetalBackend>,
    ) -> Result<Self, ModelError> {
        let b = self.model.cx.backend().clone();
        let scratch = VisionScratch::for_max_image(&b, &tower.cfg, Tiles::default())?;
        self.with_vision(tower, scratch)
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Configure the boundary token id (e.g. `<|message_user|>`) before which a pinned early
    /// anchor checkpoint is saved (survives rolling `CKPT_KEEP` evictions for compactions & forks).
    pub fn with_anchor_token(mut self, tok: Option<u32>) -> Self {
        self.anchor_token = tok;
        self
    }

    /// Checkpoint and reuse decoded (generated) token rows across turns (`false` by default in
    /// `InklingCore::new`; enabled by default in `--serve`).
    pub fn with_reuse_decode_prefix(mut self, enable: bool) -> Self {
        self.reuse_decode_prefix = enable;
        self
    }

    /// Configure `(thinking_open_id, end_message_id)` so opt-in decode reuse saves a checkpoint
    /// right after the thinking block closes (protects thinking reuse if tool JSON canonicalizes).
    pub fn with_thinking_tokens(mut self, thinking_open: u32, end_message: u32) -> Self {
        self.thinking_tokens = Some((thinking_open, end_message));
        self
    }

    /// Set the idle prefill chunk size (`info.chunk`, clamped to `1..=MAX_PREFILL_ROWS`).
    /// Busy peer-decoding slices remain bounded by `SLICE_BUSY` in the engine thread.
    pub fn with_prefill_chunk(mut self, chunk: u32) -> Self {
        self.info.chunk = chunk.clamp(1, model_inkling2::attend::MAX_PREFILL_ROWS);
        self
    }

    /// Pinned anchor checkpoint position of `slot`, if any (tests, diagnostics).
    pub fn pinned_checkpoint(&self, slot: usize) -> Option<u32> {
        self.slots.get(slot).and_then(|s| s.ckpts.pinned())
    }

    /// Whether opt-in decode-prefix reuse is enabled on this core.
    pub fn reuses_decode_prefix(&self) -> bool {
        self.reuse_decode_prefix
    }

    /// Minimum prefix length (tokens) required to promote a cross-slot fork into a shared
    /// 2-region prefix (`SHARED_PREFIX_MIN_TOKENS = 4096` by default; tests may configure smaller).
    pub fn with_shared_prefix_min(mut self, min_tokens: u32) -> Self {
        self.shared_prefix_min = min_tokens;
        self
    }

    /// Optional byte budget cap for the live `SharedPrefixBank` (`None` = unbounded).
    pub fn with_shared_prefix_max_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.shared_prefixes.set_max_bytes(max_bytes);
        self
    }

    /// Configured minimum prefix length (tokens) for shared-prefix promotion.
    pub fn shared_prefix_min(&self) -> u32 {
        self.shared_prefix_min
    }

    /// `(shared_id, shared_len)` currently attached to `slot`, if any (diagnostics/tests).
    pub fn slot_shared_prefix(&self, slot: usize) -> Option<(u64, u32)> {
        self.slots.get(slot)?.slot.store.shared_prefix()
    }

    /// Number of live `SharedPrefix` entries currently referenced by at least one slot.
    pub fn live_shared_prefixes(&mut self) -> usize {
        self.shared_prefixes.live_count()
    }

    /// Total device bytes of all live `SharedPrefix` entries currently referenced by slots.
    pub fn live_shared_prefix_bytes(&mut self) -> u64 {
        self.shared_prefixes.live_bytes()
    }

    /// Attach an open [`InklingDiskTier`] for persistent prefix save & restore (`HR-NAX F6`).
    pub fn with_disk_tier(mut self, tier: InklingDiskTier) -> Self {
        self.disk = Some(tier);
        self
    }

    /// Install an [`InklingDiskTier`] after startup warm-up so warm-up stays unseen by the disk cache.
    pub fn set_disk_tier(&mut self, tier: InklingDiskTier) {
        self.disk = Some(tier);
    }

    /// Attached disk prefix cache tier, if enabled.
    pub fn disk_tier(&self) -> Option<&InklingDiskTier> {
        self.disk.as_ref()
    }

    /// Drain all pending idle disk staging jobs and wait for the background writer thread to finish.
    pub fn flush_disk(&mut self) {
        loop {
            match self.idle_work() {
                IdleWork::Did => {}
                IdleWork::Blocked => {
                    if let Some(t) = self.disk.as_ref() {
                        t.sync();
                    }
                }
                IdleWork::Nothing => break,
            }
        }
        if let Some(t) = self.disk.as_ref() {
            t.sync();
        }
    }

    /// Lock every slot's gate into always-draft mode (for deterministic exactness tests).
    pub fn with_always_draft(mut self) -> Self {
        for s in &mut self.slots {
            if let Some(d) = &mut s.draft {
                d.always_draft = true;
                d.gate = dflash::Gate::always_draft();
            }
        }
        self
    }

    /// Override the gate configuration on every slot.
    pub fn with_gate_config(mut self, cfg: GateConfig) -> Self {
        for s in &mut self.slots {
            if let Some(d) = &mut s.draft {
                d.gate_cfg = cfg;
                if !d.always_draft {
                    d.gate = dflash::Gate::new(cfg);
                }
            }
        }
        self
    }

    pub fn model(&self) -> &Model<MetalBackend> {
        &self.model
    }

    pub fn policy(&self) -> Policy {
        self.policy
    }

    pub fn cost_table(&self) -> &CostTable {
        &self.cost
    }

    /// Active deterministic [`CostModel`] on `slot` (tests, diagnostics).
    pub fn slot_cost_model(&self, slot: usize) -> Option<CostModel> {
        self.slots
            .get(slot)
            .and_then(|s| s.draft.as_ref())
            .map(|d| d.cost_model)
    }

    /// The live checkpoint positions of `slot`, ascending (tests, metrics).
    pub fn checkpoints(&self, slot: usize) -> Vec<u32> {
        self.slots
            .get(slot)
            .map_or_else(Vec::new, |s| s.ckpts.positions())
    }

    /// The image spans currently recorded in `slot`'s prefix ledger (tests).
    pub fn ledger_spans(&self, slot: usize) -> Vec<ImageSpan> {
        self.slots
            .get(slot)
            .map_or_else(Vec::new, |s| s.ledger.spans().to_vec())
    }

    /// Current gate state of `slot`, if a drafter is attached.
    pub fn slot_gate_state(&self, slot: usize) -> Option<GateState> {
        self.slots
            .get(slot)
            .and_then(|s| s.draft.as_ref().map(|d| d.gate.state()))
    }

    /// Per-request speculative decoding stats of `slot`, if a drafter is attached.
    pub fn slot_spec_stats(&self, slot: usize) -> Option<RequestSpecStats> {
        self.slots
            .get(slot)
            .and_then(|s| s.draft.as_ref().map(|d| d.stats))
    }

    /// Override the monotonic clock used for RAM slot idle-time decay in `choose_slot` (tests).
    pub fn with_clock(mut self, clock: SlotClock) -> Self {
        self.clock_now = Some(clock);
        self
    }

    fn slot(&mut self, slot: usize) -> Result<&mut InkSlot, CoreError> {
        self.slots.get_mut(slot).ok_or(CoreError::InvalidSlot(slot))
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    fn now(&self) -> Instant {
        self.clock_now.as_ref().map_or_else(Instant::now, |f| f())
    }

    fn compute_anchor_pos(&self, prompt: &[u32]) -> Option<u32> {
        let tok = self.anchor_token?;
        // Avoid spending a 205 MiB checkpoint slot and GPU blit on tiny headers (e.g. a 27-token
        // bare effort header); at the production grid of 8,192 this pins prefixes >= 512 tokens.
        let min_anchor = (self.policy.grid / 16).max(1) as usize;
        prompt
            .iter()
            .position(|&id| id == tok)
            .filter(|&i| i >= min_anchor && i < prompt.len())
            .and_then(|i| u32::try_from(i).ok())
    }

    /// Empties `slot`: no context, no checkpoint, no ledger, no drafter ring.
    fn wipe(&mut self, slot: usize) -> Result<(), CoreError> {
        if let Some(t) = &mut self.disk {
            t.drop_stage(slot);
        }
        let b = self.model.cx.backend().clone();
        let s = self.slot(slot)?;
        s.slot.clear(b.as_ref()).map_err(backend_err)?;
        s.ledger.clear();
        s.ckpts.clear();
        s.media.clear();
        s.last_used = 0;
        s.last_used_at = None;
        s.anchor_pos = None;
        s.prompt_len = None;
        s.last_prefill_end = 0;
        s.decoded_ids.clear();
        s.decoded_ledger_len = 0;
        s.saw_thinking = false;
        s.thinking_end_pos = None;
        s.saved_thinking_ckpt = false;
        if let Some(d) = &mut s.draft {
            d.on_wipe();
        }
        Ok(())
    }

    /// Restores `entry` at checkpoint `pos` from the disk tier into `slot`. Returns `Ok(true)` on
    /// verified restore, or `Ok(false)` on damage/refusal (caller must wipe `slot` before reuse).
    #[allow(clippy::too_many_arguments)]
    fn restore_from_disk(
        &mut self,
        slot: usize,
        entry: u64,
        pos: u32,
        prompt: &[u32],
        spans: &[ImageSpan],
        anchor_pos: Option<u32>,
        tick: u64,
        now: Instant,
    ) -> Result<bool, CoreError> {
        let kit = self.model.kit.clone();
        let b = self.model.cx.backend().clone();
        let Some(tier) = self.disk.as_ref() else {
            return Ok(false);
        };
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        if s.slot.failed || s.slot.open_rows() != 0 {
            s.slot.clear(b.as_ref()).map_err(backend_err)?;
        } else {
            s.slot.store.drop_shared();
        }
        let has_gpu_drafter = s.draft.as_ref().is_some_and(SlotDraft::is_gpu);
        let res = tier.restore(entry, u64::from(pos), prompt, spans, |part| match part {
            RestorePart::Seg {
                start,
                end,
                upto,
                bytes,
            } => {
                let seg_len = u32::try_from(end.saturating_sub(start))
                    .map_err(|_| "segment length overflow".to_owned())?;
                let write_len = u32::try_from(upto.min(end).saturating_sub(start))
                    .map_err(|_| "segment write length overflow".to_owned())?;
                let start_u32 =
                    u32::try_from(start).map_err(|_| "segment start overflow".to_owned())?;
                s.slot
                    .store
                    .full_rows_from_host_prefix(&kit, start_u32, seg_len, write_len, bytes)
                    .map_err(|e| e.to_string())
            }
            RestorePart::Ck {
                pos: ck_pos,
                ckpt_bytes,
                drafter_bytes,
            } => {
                if has_gpu_drafter && drafter_bytes.is_none() {
                    return Err("disk checkpoint missing drafter ring".to_owned());
                }
                s.slot
                    .store
                    .set_restored_len(ck_pos)
                    .map_err(|e| e.to_string())?;
                s.ckpts.clear();
                let pin_at = anchor_pos == Some(ck_pos);
                if s.ckpts.policy().keep > 0 {
                    s.ckpts
                        .load_from_host(&kit, ck_pos, ckpt_bytes, pin_at)
                        .map_err(|e| e.to_string())?;
                    let ck = s
                        .ckpts
                        .at(ck_pos)
                        .ok_or_else(|| "missing loaded ckpt".to_owned())?;
                    let mut batch = b.begin();
                    ck.restore(&kit, &mut batch, &mut s.slot.store)
                        .map_err(|e| e.to_string())?;
                    b.wait(b.commit(batch)).map_err(|e| e.to_string())?;
                } else {
                    let mut tmp_ck = model_inkling2::ckpt::Ckpt::alloc(b.as_ref(), &s.slot.store)
                        .map_err(|e| e.to_string())?;
                    tmp_ck
                        .from_host(&kit, ck_pos, ckpt_bytes)
                        .map_err(|e| e.to_string())?;
                    let mut batch = b.begin();
                    tmp_ck
                        .restore(&kit, &mut batch, &mut s.slot.store)
                        .map_err(|e| e.to_string())?;
                    b.wait(b.commit(batch)).map_err(|e| e.to_string())?;
                }
                if let Some(d) = &mut s.draft {
                    d.on_begin_from_disk(prompt, ck_pos, drafter_bytes)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            }
        });
        if res != Restored::Ok {
            return Ok(false);
        }
        let restored_spans: Vec<ImageSpan> = spans
            .iter()
            .filter(|sp| sp.first < u64::from(pos))
            .cloned()
            .collect();
        s.ledger.clear();
        s.ledger.extend(&prompt[..pos as usize], &restored_spans);
        s.last_prefill_end = pos;
        s.last_used = tick;
        s.last_used_at = Some(now);
        s.active = true;
        s.anchor_pos = anchor_pos;
        s.prompt_len = Some(prompt.len() as u64);
        Ok(true)
    }

    fn begin_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        spans: &[ImageSpan],
    ) -> Result<usize, CoreError> {
        let kit = self.model.kit.clone();
        let b = self.model.cx.backend().clone();
        let anchor_pos = self.compute_anchor_pos(prompt);
        let tick = self.next_tick();
        let now = self.now();

        if let Some(t) = &mut self.disk {
            t.drop_stage(slot);
        }

        {
            let s = self.slot(slot)?;
            if let Some(d) = &mut s.draft {
                let _ = d.flush_commit(b.as_ref(), &mut s.slot);
            }
            s.last = None;
            s.last_argmax = None;
            s.last_topk = None;
            s.pending = None;
            s.media.clear();
            s.decoded_ids.clear();
            s.decoded_ledger_len = 0;
            s.saw_thinking = false;
            s.thinking_end_pos = None;
            s.saved_thinking_ckpt = false;
            s.anchor_pos = anchor_pos;
            s.prompt_len = Some(prompt.len() as u64);
            s.active = true;
        }

        let mut r_self = {
            let s = &self.slots[slot];
            if s.slot.failed {
                0
            } else {
                ckpt::reusable(&s.ledger, &s.ckpts, prompt, spans)
            }
        };

        // Scan every other slot (free or busy, as long as idle between steps) for a strictly longer
        // reusable checkpoint that can be forked into `slot` via GPU-to-GPU copy (Part B).
        let mut best_other: Option<(usize, u32)> = None;
        for (src_idx, src) in self.slots.iter().enumerate() {
            if src_idx == slot || src.slot.failed || src.slot.open_rows() != 0 {
                continue;
            }
            let r = ckpt::reusable(&src.ledger, &src.ckpts, prompt, spans);
            if r > 0 && r <= src.slot.len() && best_other.is_none_or(|(_, br)| r > br) {
                best_other = Some((src_idx, r));
            }
        }

        // Check the disk prefix cache when no RAM slot holds a longer reusable prefix (HR-NAX F6).
        if self.disk.is_some() {
            let best_ram = r_self.max(best_other.map_or(0, |(_, r)| r));
            let disk_cand = self.disk.as_ref().and_then(|t| t.best(prompt, spans));
            if let Some((entry_id, reach)) = disk_cand
                && reach > u64::from(best_ram)
                && reach <= self.info.ctx_size
                && let Ok(at) = u32::try_from(reach)
            {
                if self
                    .restore_from_disk(slot, entry_id, at, prompt, spans, anchor_pos, tick, now)?
                {
                    return Ok(at as usize);
                }
                // Damaged or refused disk entry: wipe slot cleanly (never partial restore), record
                // miss, and fall through to another RAM slot or cold prefill.
                if let Some(t) = self.disk.as_ref() {
                    t.record_miss();
                }
                self.wipe(slot)?;
                let s = self.slot(slot)?;
                s.active = true;
                s.anchor_pos = anchor_pos;
                s.prompt_len = Some(prompt.len() as u64);
                s.last_used = tick;
                s.last_used_at = Some(now);
                r_self = 0;
            } else if let Some(t) = self.disk.as_ref() {
                t.record_miss();
            }
        }

        if let Some((src_idx, at)) = best_other
            && at > r_self
        {
            // Flush any in-flight async commit on `src` before copying its committed full-KV rows.
            let flush_ok = {
                let src = &mut self.slots[src_idx];
                match &mut src.draft {
                    Some(d) => d.flush_commit(b.as_ref(), &mut src.slot).is_ok(),
                    None => true,
                }
            };
            if flush_ok
                && !self.slots[src_idx].slot.failed
                && self.slots[src_idx].slot.open_rows() == 0
                && at <= self.slots[src_idx].slot.len()
                && self.slots[src_idx].ckpts.at(at).is_some()
            {
                if self.slots[slot].slot.failed || self.slots[slot].slot.open_rows() != 0 {
                    self.slots[slot]
                        .slot
                        .clear(b.as_ref())
                        .map_err(backend_err)?;
                }
                let mut batch = b.begin();
                let mut sp_promoted: Option<([u8; 32], Arc<SharedPrefix<MetalBackend>>, bool)> =
                    None;
                if at >= self.shared_prefix_min && self.shared_prefix_min > 0 {
                    let prefix_key = shared_prefix_digest(
                        self.slots[src_idx].slot.store.spec().elem,
                        at,
                        &prompt[..at as usize],
                        spans,
                    );
                    if let Some(sp) = self.slots[src_idx].slot.store.shared_prefix_exact(at) {
                        self.shared_prefixes.insert(prefix_key, &sp);
                        sp_promoted = Some((prefix_key, sp, false));
                    } else if let Some(sp) = self.shared_prefixes.get(&prefix_key) {
                        sp_promoted = Some((prefix_key, sp, true));
                    } else {
                        let needed = self.slots[src_idx].slot.store.full_rows_bytes(at);
                        if self.shared_prefixes.can_fit(needed) {
                            let sp_id = self.shared_prefixes.next_id();
                            let sp = SharedPrefix::promote_from(
                                &kit,
                                &mut batch,
                                &self.slots[src_idx].slot.store,
                                at,
                                sp_id,
                            )
                            .map_err(backend_err)?;
                            sp_promoted = Some((prefix_key, sp, true));
                        }
                    }
                }
                let (src_slot, dst_slot) = if src_idx < slot {
                    let (left, right) = self.slots.split_at_mut(slot);
                    (&left[src_idx], &mut right[0])
                } else {
                    let (left, right) = self.slots.split_at_mut(src_idx);
                    (&right[0], &mut left[slot])
                };
                let src_ck = src_slot.ckpts.at(at).expect("checked live checkpoint");
                let src_pin = src_slot.ckpts.pinned().filter(|&p| p < at);
                let pin_at = anchor_pos == Some(at) || src_slot.ckpts.pinned() == Some(at);
                let mut copy_positions = Vec::with_capacity(2);
                let kv_res = if let Some((_, ref sp, _)) = sp_promoted {
                    dst_slot.slot.store.attach_shared_fork(Arc::clone(sp))
                } else {
                    dst_slot
                        .slot
                        .store
                        .copy_prefix_from(&kit, &mut batch, &src_slot.slot.store, at)
                };
                let r = kv_res
                    .and_then(|()| src_ck.restore(&kit, &mut batch, &mut dst_slot.slot.store))
                    .and_then(|()| {
                        dst_slot.ckpts.clear();
                        let o = dst_slot
                            .ckpts
                            .copy_ckpt_from(&kit, &mut batch, src_ck, pin_at)?;
                        if o.saved {
                            copy_positions.push(at);
                        }
                        if let Some(pin_pos) = src_pin
                            && dst_slot.ckpts.policy().keep >= 2
                            && let Some(src_pin_ck) = src_slot.ckpts.at(pin_pos)
                        {
                            let op = dst_slot
                                .ckpts
                                .copy_ckpt_from(&kit, &mut batch, src_pin_ck, true)?;
                            if op.saved {
                                copy_positions.push(pin_pos);
                            }
                        }
                        Ok(())
                    })
                    .map_err(backend_err)
                    .and_then(|()| {
                        if let (Some(src_d), Some(dst_d)) = (&src_slot.draft, &mut dst_slot.draft) {
                            dst_d.on_begin_fork_from(
                                prompt,
                                at,
                                src_d,
                                &copy_positions,
                                &mut batch,
                            )?;
                        }
                        Ok(())
                    })
                    .and_then(|()| b.wait(b.commit(batch)).map_err(backend_err));
                if let Err(e) = r {
                    self.wipe(slot)?;
                    return Err(e);
                }
                let copied_spans: Vec<ImageSpan> = src_slot
                    .ledger
                    .spans()
                    .iter()
                    .filter(|sp| sp.first < u64::from(at))
                    .cloned()
                    .collect();
                dst_slot.ledger.clear();
                dst_slot
                    .ledger
                    .extend(&prompt[..at as usize], &copied_spans);
                dst_slot.last_prefill_end = at;
                dst_slot.prompt_len = Some(prompt.len() as u64);
                dst_slot.last_used = tick;
                dst_slot.last_used_at = Some(now);
                if let Some((prefix_key, sp, attach_src)) = sp_promoted {
                    self.shared_prefixes.insert(prefix_key, &sp);
                    if attach_src {
                        let _ = self.slots[src_idx].slot.store.attach_shared_in_place(sp);
                    }
                }
                return Ok(at as usize);
            }
        }

        if r_self == 0 {
            self.wipe(slot)?;
            let s = self.slot(slot)?;
            s.active = true;
            s.anchor_pos = anchor_pos;
            s.prompt_len = Some(prompt.len() as u64);
            s.last_used = tick;
            s.last_used_at = Some(now);
            if let Some(d) = &mut s.draft {
                d.on_begin(prompt, 0, None)?;
            }
            return Ok(0);
        }
        let at = r_self;
        let s = self.slot(slot)?;
        let mut batch = b.begin();
        let ck = s.ckpts.at(at).expect("a live checkpoint");
        let r = ck
            .restore(&kit, &mut batch, &mut s.slot.store)
            .map_err(backend_err)
            .and_then(|()| {
                if let Some(d) = &mut s.draft {
                    d.on_begin(prompt, at, Some(&mut batch))?;
                }
                Ok(())
            })
            .and_then(|()| b.wait(b.commit(batch)).map_err(backend_err));
        if let Err(e) = r {
            self.wipe(slot)?;
            return Err(e);
        }
        s.ckpts.drop_above(at);
        s.ledger.truncate(at as usize);
        s.last_prefill_end = at;
        s.last_used = tick;
        s.last_used_at = Some(now);
        Ok(at as usize)
    }

    /// Record newly decided tokens on `slot` when opt-in decode-prefix reuse is enabled, and save a
    /// mid-decode checkpoint right after `<|content_thinking|>...<|end_message|>` commits so thinking
    /// tokens remain reusable even if downstream tool-call JSON canonicalizes differently on the next turn.
    fn record_decoded(&mut self, slot: usize, tokens: &[u32]) -> Result<(), CoreError> {
        if !self.reuse_decode_prefix || tokens.is_empty() {
            return Ok(());
        }
        let b = self.model.cx.backend().clone();
        let kit = self.model.kit.clone();
        let thinking_tokens = self.thinking_tokens;
        let s = self.slot(slot)?;
        let old_len = s.decoded_ids.len();
        s.decoded_ids.extend_from_slice(tokens);

        let Some((think_open, end_msg)) = thinking_tokens else {
            return Ok(());
        };
        if s.saved_thinking_ckpt {
            return Ok(());
        }
        for (off, &tok) in tokens.iter().enumerate() {
            let idx = old_len + off;
            if !s.saw_thinking {
                if tok == think_open {
                    s.saw_thinking = true;
                }
            } else if s.thinking_end_pos.is_none() && tok == end_msg {
                s.thinking_end_pos = Some(s.last_prefill_end.saturating_add((idx + 1) as u32));
            }
        }
        if let Some(te_pos) = s.thinking_end_pos
            && s.slot.len() >= te_pos
            && !s.slot.failed
            && s.ckpts.policy().keep > 0
        {
            if let Some(d) = &mut s.draft {
                d.flush_commit(b.as_ref(), &mut s.slot)?;
            }
            let committed = (s.slot.len() as usize).saturating_sub(s.last_prefill_end as usize);
            if committed > s.decoded_ledger_len
                && committed <= s.decoded_ids.len()
                && s.ledger.ids().len() == s.last_prefill_end as usize + s.decoded_ledger_len
            {
                s.ledger
                    .extend(&s.decoded_ids[s.decoded_ledger_len..committed], &[]);
                s.decoded_ledger_len = committed;
                let mut batch = b.begin();
                let outcome = s
                    .ckpts
                    .save_with_pin(&kit, &mut batch, &s.slot.store, false)
                    .map_err(backend_err)?;
                if outcome.saved
                    && let Some(d) = &mut s.draft
                {
                    d.on_ckpt_save_evicting(s.slot.len(), outcome.evicted, &mut batch)?;
                }
                b.wait(b.commit(batch)).map_err(backend_err)?;
                s.saved_thinking_ckpt = true;
            }
        }
        Ok(())
    }

    /// Feeds the pending token of `slot`, if any, leaving the head's next row in `last`.
    fn feed_pending(&mut self, slot: usize) -> Result<(), CoreError> {
        let ctx = self.info.ctx_size;
        let model = &self.model;
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        let Some(tok) = s.pending.take() else {
            return Ok(());
        };
        let (row, am, tk) =
            draft_round::feed_one(model, slot, ctx, &mut s.slot, tok, s.draft.as_mut())?;
        s.last = Some(row);
        s.last_argmax = am;
        s.last_topk = tk;
        Ok(())
    }
}

/// Plan non-blocking disk staging for `slot`. Enforces strict X1 invariance: unless
/// `reuse_decode_prefix` is explicitly opted-in, only prefill-written rows and checkpoints
/// (`<= s.last_prefill_end`) are ever planned for disk persistence.
fn plan_slot_disk_stage(
    disk: &mut Option<InklingDiskTier>,
    slot: usize,
    s: &InkSlot,
    reuse_decode_prefix: bool,
) {
    let Some(tier) = disk.as_mut() else {
        return;
    };
    if s.slot.failed {
        tier.drop_stage(slot);
        return;
    }
    let limit = if reuse_decode_prefix {
        s.ledger.ids().len().min(s.slot.len() as usize)
    } else {
        (s.last_prefill_end as usize)
            .min(s.ledger.ids().len())
            .min(s.slot.len() as usize)
    };
    if limit == 0 || limit < tier.min_tokens() as usize {
        tier.drop_stage(slot);
        return;
    }
    let cks: Vec<u64> = s
        .ckpts
        .positions()
        .into_iter()
        .filter(|&p| p > 0 && p as usize <= limit)
        .map(u64::from)
        .collect();
    if cks.is_empty() {
        return;
    }
    tier.plan_stage(slot, &s.ledger.ids()[..limit], s.ledger.spans(), &cks);
}

fn validate_media_items(
    slot: usize,
    items: &[MediaItem],
    max_pos: u64,
) -> Result<Vec<ImageSpan>, CoreError> {
    let mut spans = Vec::with_capacity(items.len());
    let mut ranges = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        vision::check_size(item.rows, item.cols)
            .map_err(|e| CoreError::Backend(format!("slot {slot}: image[{idx}]: {e}")))?;
        let px_count = (item.rows as usize)
            .checked_mul(item.cols as usize)
            .ok_or_else(|| {
                CoreError::Backend(format!("slot {slot}: image[{idx}] pixel count overflow"))
            })?;
        let rgb_len = px_count.checked_mul(3);
        let rgba_len = px_count.checked_mul(4);
        if Some(item.pixels.len()) != rgb_len && Some(item.pixels.len()) != rgba_len {
            return Err(CoreError::Backend(format!(
                "slot {slot}: image[{idx}] pixel buffer length {} does not match {}x{} RGB8 or RGBA8",
                item.pixels.len(),
                item.rows,
                item.cols
            )));
        }
        let len = u64::from(vision::image_tokens(item.rows, item.cols));
        let end = item.first_pos.checked_add(len).ok_or_else(|| {
            CoreError::Backend(format!("slot {slot}: image[{idx}] span overflow"))
        })?;
        if end > max_pos {
            return Err(CoreError::Backend(format!(
                "slot {slot}: image[{idx}] span {}..{end} exceeds bound {max_pos}",
                item.first_pos
            )));
        }
        spans.push(ImageSpan {
            first: item.first_pos,
            len,
            hash: Some(item.sha256),
        });
        ranges.push((item.first_pos, end));
    }
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(CoreError::Backend(format!(
                "slot {slot}: overlapping image spans {}..{} and {}..{}",
                w[0].0, w[0].1, w[1].0, w[1].1
            )));
        }
    }
    Ok(spans)
}

fn item_to_rgb(item: &MediaItem) -> Rgb {
    let px_count = item.rows as usize * item.cols as usize;
    if item.pixels.len() == px_count * 3 {
        Rgb {
            height: item.rows,
            width: item.cols,
            data: item.pixels.clone(),
        }
    } else {
        vision::preprocess::composite(&item.pixels, item.rows, item.cols)
    }
}
impl Core for InklingCore {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn has_drafter(&self) -> bool {
        self.has_drafter
    }

    fn set_draft(&mut self, slot: usize, enable: bool) {
        if let Some(s) = self.slots.get_mut(slot)
            && let Some(d) = &mut s.draft
        {
            d.enabled = enable;
        }
    }

    fn spec_summary(&self, slot: usize) -> Option<String> {
        self.slots
            .get(slot)
            .and_then(|s| s.draft.as_ref())
            .and_then(SlotDraft::summary_line)
    }

    fn warm_spec_pipelines(&mut self) -> Result<(), CoreError> {
        if !self.has_drafter || self.slots.is_empty() {
            return Ok(());
        }
        let ctx_size = self.info.ctx_size;
        if ctx_size < 16 {
            return Ok(());
        }
        let b = self.model.cx.backend().clone();
        {
            let s0 = &mut self.slots[0];
            if let Some(d) = &mut s0.draft {
                d.flush_commit(b.as_ref(), &mut s0.slot)?;
            }
        }
        self.wipe(0)?;
        let mut calibrated: Option<CostModel> = None;
        {
            let vcap = (self.model.cfg.vocab as u32).max(2);
            let tok_at = |i: usize| -> u32 { ((i as u32) % (vcap - 1)) + 1 };
            let s = &mut self.slots[0];
            let Some(d) = &mut s.draft else {
                return Ok(());
            };
            if !matches!(d.kind, SlotDraftKind::Gpu { .. }) {
                return Ok(());
            }
            // 1. Single-token plain decode (compiles TR=1 msg_gate / depth_rms_norm / decode_1).
            let _ =
                draft_round::feed_one(&self.model, 0, ctx_size, &mut s.slot, tok_at(0), Some(d))?;

            // 2. Branching 4-row tree at pos0 = 1 (SINGLE=true) + non-contiguous side-branch commit.
            let vtree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 0]).map_err(backend_err)?;
            let ids4 = [tok_at(0), tok_at(1), tok_at(2), tok_at(3)];
            if let SlotDraftKind::Gpu {
                drafter,
                ring,
                taps,
                ..
            } = &mut d.kind
            {
                let step = VerifyStep::begin_tree(
                    &self.model,
                    &mut s.slot,
                    &ids4,
                    Some(&vtree),
                    Some(&drafter.cfg.tap_ids),
                    Some(taps),
                )
                .map_err(backend_err)?;
                let ticket = step
                    .commit_path_with_ring_async(
                        &self.model,
                        &mut s.slot,
                        &[0, 3],
                        drafter,
                        ring,
                        taps,
                    )
                    .map_err(backend_err)?;
                b.wait(ticket).map_err(backend_err)?;
            }

            // 2.5. Pre-compile every row-specialized target (`ROWS = 1..=16` attention waves,
            // `o_proj`, `lm_head` for both F32 target verify and BF16 drafter readout, dynamic
            // conv projs, router logits) and drafter (`TR = 1..=8, 16` `ds_matmul_bf16`,
            // `hidden_projection`) pipeline on unrun batches (zero GPU execution, zero extra
            // persistent scratch) so mid-request tree-size or accept-count changes never JIT-stall.
            self.model
                .warm_decode_rows_pipelines()
                .map_err(backend_err)?;
            if let SlotDraftKind::Gpu { drafter, .. } = &d.kind {
                drafter.warm_decode_pipelines().map_err(backend_err)?;
            }

            // 3. Warm 8-row and 16-row tree verify + draft_lattice, then calibrate a deterministic
            // hardware CostModel across (draft_ms, verify_1_ms, verify_8_ms, verify_16_ms).
            if let SlotDraftKind::Gpu {
                drafter,
                ring,
                taps,
                bufs,
                ..
            } = &mut d.kind
            {
                let vtree8 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 3, 0, 5, 1])
                    .map_err(backend_err)?;
                let ids8: [u32; 8] = std::array::from_fn(tok_at);
                let vtree16 = VerifyTree::from_parents(&[
                    u32::MAX,
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    0,
                    8,
                    9,
                    1,
                    11,
                    2,
                    13,
                    3,
                ])
                .map_err(backend_err)?;
                let ids16: [u32; 16] = std::array::from_fn(tok_at);
                let cal_m = drafter.cfg.block_size.saturating_sub(1).clamp(1, 7);
                let target = InklingDraftTarget::from_drafter_cfg(&self.model, &drafter.cfg);
                let anchor = u64::from(s.slot.len());

                // Unmeasured JIT compile pass for draft_lattice, 1-row, 8-row, and 16-row verify.
                let ids1 = [tok_at(0)];
                let (_, _, prev_res) = drafter
                    .draft_lattice_into_after(&target, ring, bufs, tok_at(0), anchor, cal_m, None)
                    .map_err(backend_err)?;
                prev_res.map_err(backend_err)?;
                let s1 = VerifyStep::begin_tree(
                    &self.model,
                    &mut s.slot,
                    &ids1,
                    None,
                    Some(&drafter.cfg.tap_ids),
                    Some(taps),
                )
                .map_err(backend_err)?;
                s1.commit(&self.model, &mut s.slot, 0)
                    .map_err(backend_err)?;
                let s8 = VerifyStep::begin_tree(
                    &self.model,
                    &mut s.slot,
                    &ids8,
                    Some(&vtree8),
                    Some(&drafter.cfg.tap_ids),
                    Some(taps),
                )
                .map_err(backend_err)?;
                s8.commit(&self.model, &mut s.slot, 0)
                    .map_err(backend_err)?;
                let has_16 = u64::from(s.slot.len()) + 16 <= ctx_size;
                if has_16 {
                    let s16 = VerifyStep::begin_tree(
                        &self.model,
                        &mut s.slot,
                        &ids16,
                        Some(&vtree16),
                        Some(&drafter.cfg.tap_ids),
                        Some(taps),
                    )
                    .map_err(backend_err)?;
                    s16.commit(&self.model, &mut s.slot, 0)
                        .map_err(backend_err)?;
                }

                // Two warm timing passes (min-of-2 rejects transient OS scheduling preemptions).
                let mut best_draft_ms = f64::INFINITY;
                let mut best_v1_ms = f64::INFINITY;
                let mut best_v8_ms = f64::INFINITY;
                let mut best_v16_ms = f64::INFINITY;
                for _ in 0..2 {
                    let (_, wall_s, pr) = drafter
                        .draft_lattice_into_after(
                            &target,
                            ring,
                            bufs,
                            tok_at(0),
                            anchor,
                            cal_m,
                            None,
                        )
                        .map_err(backend_err)?;
                    pr.map_err(backend_err)?;
                    best_draft_ms = best_draft_ms.min(wall_s * 1000.0);

                    let t1 = Instant::now();
                    let st1 = VerifyStep::begin_tree(
                        &self.model,
                        &mut s.slot,
                        &ids1,
                        None,
                        Some(&drafter.cfg.tap_ids),
                        Some(taps),
                    )
                    .map_err(backend_err)?;
                    best_v1_ms = best_v1_ms.min(t1.elapsed().as_secs_f64() * 1000.0);
                    st1.commit(&self.model, &mut s.slot, 0)
                        .map_err(backend_err)?;

                    let t8 = Instant::now();
                    let st8 = VerifyStep::begin_tree(
                        &self.model,
                        &mut s.slot,
                        &ids8,
                        Some(&vtree8),
                        Some(&drafter.cfg.tap_ids),
                        Some(taps),
                    )
                    .map_err(backend_err)?;
                    best_v8_ms = best_v8_ms.min(t8.elapsed().as_secs_f64() * 1000.0);
                    st8.commit(&self.model, &mut s.slot, 0)
                        .map_err(backend_err)?;

                    if has_16 {
                        let t16 = Instant::now();
                        let st16 = VerifyStep::begin_tree(
                            &self.model,
                            &mut s.slot,
                            &ids16,
                            Some(&vtree16),
                            Some(&drafter.cfg.tap_ids),
                            Some(taps),
                        )
                        .map_err(backend_err)?;
                        best_v16_ms = best_v16_ms.min(t16.elapsed().as_secs_f64() * 1000.0);
                        st16.commit(&self.model, &mut s.slot, 0)
                            .map_err(backend_err)?;
                    }
                }
                let v16 = if has_16 { best_v16_ms } else { f64::NAN };
                let kv_elem_bytes = match s.slot.store.spec().elem {
                    gpu_rt::Elem::F32 => 4.0,
                    gpu_rt::Elem::U8 => 1.125,
                    _ => 2.0,
                };
                let cm = CostModel::from_calibration(best_draft_ms, best_v1_ms, best_v8_ms, v16)
                    .with_kv_elem_bytes(kv_elem_bytes);
                eprintln!(
                    "hivengine: spec-cal: draft {:.2}ms v1 {:.2}ms v8 {:.2}ms v16 {:.2}ms slope_lo {:.2}ms slope_hi {:.2}ms kv_b {:.2}",
                    cm.draft_ms,
                    cm.verify_base_ms,
                    best_v8_ms,
                    best_v16_ms,
                    cm.verify_slope_ms,
                    cm.verify_slope_hi_ms,
                    cm.kv_elem_bytes,
                );
                calibrated = Some(cm);
            }

            // 4. Multi-chunk branching tree & non-tree decode crossing both sliding (128) and
            // full (256) chunk boundaries (`SINGLE=false` + `attn_combine`, plus drafter
            // `block_attend` `SINGLE=false` + `combine`). Pad to land *exactly* on the chunk
            // boundary (`256` or `128`) so even short sliding windows span two chunks at `pos0`.
            let full_chunk = model_inkling2::attend::ATTN_CHUNK;
            let target_pos = if ctx_size >= u64::from(full_chunk) + 14 {
                full_chunk as usize
            } else if ctx_size >= 270 {
                256usize
            } else if ctx_size >= 140 {
                128usize
            } else {
                0usize
            };
            let pad_len = target_pos.saturating_sub(s.slot.len() as usize);
            if pad_len > 0 {
                let pad = vec![tok_at(0); pad_len];
                let inp = Input::text(&pad);
                if let SlotDraftKind::Gpu { drafter, ring, .. } = &mut d.kind {
                    prefill_with_ring(&self.model, &mut s.slot, &inp, Logits::None, drafter, ring)
                        .map_err(backend_err)?;
                }
                if let SlotDraftKind::Gpu {
                    drafter,
                    ring,
                    taps,
                    bufs,
                    ..
                } = &mut d.kind
                {
                    // Warm non-tree multi-chunk decode attention (`SINGLE=false` + `COMBINE`) at
                    // the exact chunk boundary for plain decode ticks (including gate probes) and
                    // linear chain verifies.
                    if u64::from(s.slot.len()) < ctx_size {
                        let st_plain = VerifyStep::begin_tree(
                            &self.model,
                            &mut s.slot,
                            &[tok_at(0)],
                            None,
                            Some(&drafter.cfg.tap_ids),
                            Some(taps),
                        )
                        .map_err(backend_err)?;
                        st_plain
                            .commit(&self.model, &mut s.slot, 0)
                            .map_err(backend_err)?;
                    }

                    let step = VerifyStep::begin_tree(
                        &self.model,
                        &mut s.slot,
                        &ids4,
                        Some(&vtree),
                        Some(&drafter.cfg.tap_ids),
                        Some(taps),
                    )
                    .map_err(backend_err)?;
                    let ticket = step
                        .commit_path_with_ring_async(
                            &self.model,
                            &mut s.slot,
                            &[0, 3],
                            drafter,
                            ring,
                            taps,
                        )
                        .map_err(backend_err)?;
                    b.wait(ticket).map_err(backend_err)?;

                    // Warm multi-chunk drafter `block_attend` (`SINGLE=false` + `combine`) once
                    // the ring spans more than one 256-key chunk.
                    if ring.len() + drafter.cfg.block_size > 256 {
                        let cal_m = drafter.cfg.block_size.saturating_sub(1).clamp(1, 7);
                        let target =
                            InklingDraftTarget::from_drafter_cfg(&self.model, &drafter.cfg);
                        let (_, _, pr) = drafter
                            .draft_lattice_into_after(
                                &target,
                                ring,
                                bufs,
                                tok_at(0),
                                u64::from(s.slot.len()),
                                cal_m,
                                None,
                            )
                            .map_err(backend_err)?;
                        pr.map_err(backend_err)?;
                    }
                }
            }
        }
        self.wipe(0)?;
        // Warm 2-slot batched DFlash2 (`TR=16` `ds_matmul_bf16` + `readout_pair`) when >= 2 slots exist.
        if self.slots.len() >= 2 {
            let vcap = (self.model.cfg.vocab as u32).max(2);
            let root = 1 % vcap;
            let (left, right) = self.slots.split_at_mut(1);
            if let (Some(da), Some(db)) = (left[0].draft.as_mut(), right[0].draft.as_mut())
                && let (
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
                && Arc::ptr_eq(drafter_a, drafter_b)
                && drafter_a.cfg.block_size <= 8
            {
                let cal_m = drafter_a.cfg.block_size.saturating_sub(1).clamp(1, 7);
                let target = InklingDraftTarget::from_drafter_cfg(&self.model, &drafter_a.cfg);
                let (_, _, _, pra, prb) = drafter_a
                    .draft_lattices_pair_into_after(
                        &target,
                        PairDraftIn {
                            ring: ring_a,
                            bufs: bufs_a,
                            root,
                            anchor: 0,
                            m: cal_m,
                            prev: None,
                        },
                        PairDraftIn {
                            ring: ring_b,
                            bufs: bufs_b,
                            root,
                            anchor: 0,
                            m: cal_m,
                            prev: None,
                        },
                    )
                    .map_err(backend_err)?;
                pra.map_err(backend_err)?;
                prb.map_err(backend_err)?;
            }
            self.wipe(1)?;
        }
        if let Some(cm) = calibrated {
            for s in &mut self.slots {
                if let Some(d) = &mut s.draft {
                    d.set_boot_cost_model(cm);
                }
            }
        }
        Ok(())
    }

    fn warm_attn_pipelines(&mut self) -> Result<(), CoreError> {
        let Some(first) = self.slots.first() else {
            return Ok(());
        };
        let kv_elem = first.slot.store.spec().elem;
        let with_shared_prefix =
            self.slots.len() >= 2 && self.shared_prefixes.max_bytes().is_some();
        self.model
            .warm_full_attn_chunk_pipelines(
                kv_elem,
                self.info.ctx_size,
                self.has_drafter,
                with_shared_prefix,
            )
            .map_err(backend_err)
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        self.begin_inner(slot, prompt, &[])
    }

    fn begin_with_media(
        &mut self,
        slot: usize,
        prompt: &[u32],
        items: &[MediaItem],
    ) -> Result<usize, CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }
        if !items.is_empty() && self.vision.is_none() {
            return Err(CoreError::MediaUnsupported {
                slot,
                count: items.len(),
            });
        }
        let max_pos = (prompt.len() as u64).min(self.info.ctx_size);
        let spans = validate_media_items(slot, items, max_pos)?;
        let reused = self.begin_inner(slot, prompt, &spans)?;
        if let Err(e) = self.media(slot, items) {
            let _ = self.wipe(slot);
            return Err(e);
        }
        Ok(reused)
    }

    fn media(&mut self, slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }
        self.slots[slot].media.clear();
        if items.is_empty() {
            return Ok(());
        }
        if self.vision.is_none() {
            return Err(CoreError::MediaUnsupported {
                slot,
                count: items.len(),
            });
        }
        let spans = validate_media_items(slot, items, self.info.ctx_size)?;
        let reused = u64::from(self.slots[slot].slot.len());
        let hidden = self.model.cfg.hidden as u64;
        let b = self.model.cx.backend().clone();

        let mut encoded = Vec::with_capacity(items.len());
        for (item, span) in items.iter().zip(spans) {
            if span.first < reused && !self.slots[slot].ledger.spans().contains(&span) {
                return Err(CoreError::Backend(format!(
                    "slot {slot}: image at {}..{} overlaps reused prefix 0..{reused}; call begin_with_media",
                    span.first,
                    span.first + span.len
                )));
            }
            if span.first + span.len <= reused {
                // Already encoded and committed inside the restored checkpoint.
                encoded.push(EncodedMedia { span, rows: None });
                continue;
            }
            let rgb = item_to_rgb(item);
            let px = vision::preprocess(&rgb);
            let elem_len = span.len * hidden;
            let buf = b
                .alloc((elem_len * 4).max(4), BufKind::Scratch)
                .map_err(backend_err)?;
            let out = View::new(buf, Elem::F32, elem_len);
            let vis = self.vision.as_ref().expect("checked above");
            vis.tower
                .encode(&self.model.cx, &vis.scratch, &px, &out, None)
                .map_err(backend_err)?;
            encoded.push(EncodedMedia {
                span,
                rows: Some(out),
            });
        }
        self.slots[slot].media = encoded;
        Ok(())
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        let ctx = self.info.ctx_size;
        let grid = self.policy.grid;
        let model = &self.model;
        let d = model.cfg.hidden as u64;
        let s = self
            .slots
            .get_mut(slot)
            .ok_or(CoreError::InvalidSlot(slot))?;
        if ids.is_empty() {
            if last {
                s.media.clear();
            }
            return Ok(());
        }
        let have = u64::from(s.slot.len());
        if have + ids.len() as u64 > ctx {
            return Err(CoreError::ContextExceeded {
                slot,
                have,
                add: ids.len() as u64,
                ctx_size: ctx,
            });
        }
        // Pieces end on the checkpoint grid (and the pinned early anchor boundary, if any);
        // prefill bytes do not depend on where the chunks are cut.
        let mut rest = ids;
        while !rest.is_empty() {
            let pos = s.slot.len();
            let mut step = (grid - pos % grid) as usize;
            if let Some(ap) = s.anchor_pos
                && ap > pos
            {
                step = step.min((ap - pos) as usize);
            }
            let (piece, tail) = rest.split_at(step.min(rest.len()));
            let final_piece = tail.is_empty();
            let piece_start = u64::from(pos);
            let piece_end = piece_start + piece.len() as u64;

            let mut sliced_views: Vec<(u32, View<MetalBackend>)> = Vec::new();
            let mut piece_spans: Vec<ImageSpan> = Vec::new();
            for m in &s.media {
                let img_start = m.span.first;
                let img_end = img_start + m.span.len;
                if img_start >= piece_start && img_start < piece_end {
                    piece_spans.push(m.span.clone());
                }
                let lo = piece_start.max(img_start);
                let hi = piece_end.min(img_end);
                if lo < hi {
                    let rows = m.rows.as_ref().ok_or_else(|| {
                        CoreError::Backend(format!(
                            "slot {slot}: missing encoded rows for image span {img_start}..{img_end}"
                        ))
                    })?;
                    let at = (lo - piece_start) as u32;
                    let off = (lo - img_start) * d;
                    let len = (hi - lo) * d;
                    sliced_views.push((at, rows.slice(off, len)));
                }
            }
            let patches: Vec<RowPatch<'_, MetalBackend>> = sliced_views
                .iter()
                .map(|(at, view)| RowPatch {
                    at: *at,
                    rows: view,
                })
                .collect();
            let input = Input {
                ids: piece,
                patches: &patches,
            };

            let want = if last && final_piece {
                Logits::Last
            } else {
                Logits::None
            };
            let out = if let Some(d) = &mut s.draft
                && d.enabled
                && let SlotDraftKind::Gpu { drafter, ring, .. } = &mut d.kind
            {
                let ring_cap = ring.cap() as u64;
                let min_end = piece_end + tail.len() as u64;
                let known_end = if last {
                    min_end
                } else {
                    s.prompt_len.filter(|&pl| pl >= min_end).unwrap_or(min_end)
                };
                let grid_u64 = u64::from(grid);
                let next_grid = piece_end.div_ceil(grid_u64) * grid_u64;
                let mut next_ckpt_pos = next_grid.min(known_end);
                if let Some(ap) = s.anchor_pos {
                    let ap64 = u64::from(ap);
                    if ap64 >= piece_end {
                        next_ckpt_pos = next_ckpt_pos.min(ap64);
                    }
                }
                let keep_from = next_ckpt_pos.saturating_sub(ring_cap).max(piece_start);
                let keep = piece_end.saturating_sub(keep_from) as usize;
                if keep == 0 {
                    model
                        .prefill(&mut s.slot, &input, want, None)
                        .map_err(backend_err)?
                } else {
                    prefill_with_ring_keep(model, &mut s.slot, &input, want, drafter, ring, keep)
                        .map_err(backend_err)?
                }
            } else {
                model
                    .prefill(&mut s.slot, &input, want, None)
                    .map_err(backend_err)?
            };
            s.ledger.extend(piece, &piece_spans);
            if last && final_piece {
                s.last = Some(out.ok_or(CoreError::NoLogits(slot))?);
                s.last_argmax = None;
                s.last_topk = None;
            }
            let new_pos = s.slot.len();
            s.last_prefill_end = new_pos;
            let is_anchor = s.anchor_pos == Some(new_pos);
            let on_grid = new_pos.is_multiple_of(grid);
            if is_anchor || on_grid || (last && final_piece) {
                let b = model.cx.backend();
                let mut batch = b.begin();
                let outcome = s
                    .ckpts
                    .save_with_pin(&model.kit, &mut batch, &s.slot.store, is_anchor)
                    .map_err(backend_err)?;
                if outcome.saved
                    && let Some(d) = &mut s.draft
                {
                    d.on_ckpt_save_evicting(new_pos, outcome.evicted, &mut batch)?;
                }
                b.wait(b.commit(batch)).map_err(backend_err)?;
                plan_slot_disk_stage(&mut self.disk, slot, s, self.reuse_decode_prefix);
            }
            rest = tail;
        }
        if last {
            s.media.clear();
        }
        Ok(())
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        let run = match step {
            Step::Force(ids) => {
                let mut run = Vec::with_capacity(ids.len());
                for &id in ids {
                    if id >= self.info.vocab_rows {
                        return Err(CoreError::Backend(format!(
                            "forced id {id} is outside the head's {} rows",
                            self.info.vocab_rows
                        )));
                    }
                    self.feed_pending(slot)?;
                    self.slot(slot)?.pending = Some(id);
                    run.push(id);
                }
                run
            }
            Step::Choose {
                chooser,
                prior,
                pos,
            } => {
                self.feed_pending(slot)?;
                let s = self.slots.get(slot).ok_or(CoreError::InvalidSlot(slot))?;
                let view = s.last.as_ref().ok_or(CoreError::NoLogits(slot))?;
                let row = InkRow::from_cached(
                    &self.model,
                    view,
                    &self.argmax_out,
                    s.last_argmax,
                    s.last_topk.as_ref(),
                );
                let tok = chooser.choose(pos, prior, &row)?;
                self.slot(slot)?.pending = Some(tok);
                vec![tok]
            }
        };
        self.record_decoded(slot, &run)?;
        Ok(run)
    }

    fn decode_walk(&mut self, slot: usize, step: WalkStep<'_>) -> Result<WalkOutcome, CoreError> {
        let out = {
            let ctx_size = self.info.ctx_size;
            let model = &self.model;
            let argmax_out = &self.argmax_out;
            let cost = &mut self.cost;
            let s = self
                .slots
                .get_mut(slot)
                .ok_or(CoreError::InvalidSlot(slot))?;
            draft_round::run_walk_step(
                model,
                argmax_out,
                ctx_size,
                slot,
                &mut s.slot,
                &mut s.last,
                &mut s.last_argmax,
                &mut s.last_topk,
                &mut s.pending,
                s.draft.as_mut(),
                cost,
                step,
            )?
        };
        self.record_decoded(slot, &out.run)?;
        Ok(out)
    }

    fn choose_slot(&self, free: &[usize], prompt: &[u32], items: &[MediaItem]) -> usize {
        if free.len() <= 1 {
            return free.first().copied().unwrap_or(0);
        }
        if !items.is_empty() && self.vision.is_none() {
            return free[0];
        }
        let max_pos = (prompt.len() as u64).min(self.info.ctx_size);
        let Ok(spans) = validate_media_items(0, items, max_pos) else {
            return free[0];
        };

        // Best reusable checkpoint across ALL slots (including busy ones, which can be forked in
        // ~1 ms without destroying them) and the disk tier if enabled.
        let best_ram_r = self
            .slots
            .iter()
            .filter(|s| !s.slot.failed && s.slot.open_rows() == 0)
            .map(|s| {
                let r = ckpt::reusable(&s.ledger, &s.ckpts, prompt, &spans);
                if r <= s.slot.len() { r } else { 0 }
            })
            .max()
            .unwrap_or(0);
        let best_disk_r = self
            .disk
            .as_ref()
            .and_then(|t| t.best(prompt, &spans))
            .filter(|&(_, r)| r <= self.info.ctx_size)
            .and_then(|(_, r)| u32::try_from(r).ok())
            .unwrap_or(0);
        let best_any_r = best_ram_r.max(best_disk_r);

        // 1. Prefer a non-destructive in-place continuation matching at least `best_any_r`:
        //    zero tokens of another session destroyed, zero cross-slot copy needed.
        //    Includes exact re-runs (`common >= held`) where `ckpt::reusable` steps back one
        //    checkpoint solely to leave >= 1 prompt token to prefill.
        let mut best_cont: Option<(usize, u32)> = None;
        let mut best_majority: Option<(usize, u32, u64)> = None;
        for &slot_idx in free {
            let Some(s) = self.slots.get(slot_idx) else {
                continue;
            };
            if s.slot.failed || s.slot.open_rows() != 0 {
                continue;
            }
            let held = s.ckpts.newest();
            if held == 0 {
                continue;
            }
            let common = s.ledger.common(prompt, &spans);
            let r = ckpt::reusable(&s.ledger, &s.ckpts, prompt, &spans);
            if r > s.slot.len() {
                continue;
            }
            let is_exact_tip = r > 0 && (r == held || common >= held as usize);
            let is_decode_tail = self.reuse_decode_prefix
                && s.last_prefill_end > 0
                && (r >= s.last_prefill_end || (r > 0 && common >= s.last_prefill_end as usize));
            if (is_exact_tip || is_decode_tail)
                && r >= best_any_r
                && best_cont.is_none_or(|(_, br)| r > br)
            {
                best_cont = Some((slot_idx, r));
            }
            if r > 0
                && r >= best_any_r
                && r.saturating_mul(2) >= held
                && best_majority
                    .is_none_or(|(_, br, b_lu)| r > br || (r == br && s.last_used < b_lu))
            {
                best_majority = Some((slot_idx, r, s.last_used));
            }
        }
        if let Some((slot_idx, _)) = best_cont {
            return slot_idx;
        }

        // 2. Prefer an empty or failed free slot so a cold subagent or branched prompt forks the
        //    shared prefix without wiping another session's warm KV cache (Part A + B).
        for &slot_idx in free {
            let Some(s) = self.slots.get(slot_idx) else {
                continue;
            };
            if s.slot.failed || s.ckpts.newest() == 0 {
                return slot_idx;
            }
        }

        // 3. All free slots hold live caches and none is an exact continuation: if a free slot
        //    already holds the best prefix match covering >= 50% of its held cache, reuse it
        //    in-place instead of cross-slot forking onto and stomping another unique slot's cache.
        if let Some((slot_idx, _, _)) = best_majority {
            return slot_idx;
        }

        // 4. Otherwise evict the free slot with the lowest depth-weighted replacement score
        //    `held / (1 + idle_secs / 30)` so short prompts do not stomp a deep warm session
        //    during brief pauses, while equal-depth slots strictly reduce to LRU
        //    (tie-break: oldest `last_used`, smallest held cache, lowest slot index).
        let now = self.now();
        *free
            .iter()
            .min_by_key(|&&slot_idx| {
                let s = &self.slots[slot_idx];
                let held = s.ckpts.newest();
                let idle_secs = s
                    .last_used_at
                    .map_or(u64::MAX, |t| now.saturating_duration_since(t).as_secs());
                let score = slot_eviction_score(held, idle_secs);
                (score, s.last_used, held, slot_idx)
            })
            .expect("free is non-empty")
    }

    fn supports_pair_walk(&self) -> bool {
        true
    }

    fn decode_walk_pair(
        &mut self,
        slot_a: usize,
        step_a: WalkStep<'_>,
        slot_b: usize,
        step_b: WalkStep<'_>,
    ) -> (
        Result<WalkOutcome, CoreError>,
        Result<WalkOutcome, CoreError>,
    ) {
        if slot_a == slot_b {
            let ra = self.decode_walk(slot_a, step_a);
            let rb = self.decode_walk(slot_b, step_b);
            return (ra, rb);
        }
        let n_slots = self.slots.len();
        match (slot_a < n_slots, slot_b < n_slots) {
            (false, false) => {
                return (
                    Err(CoreError::InvalidSlot(slot_a)),
                    Err(CoreError::InvalidSlot(slot_b)),
                );
            }
            (false, true) => {
                let rb = self.decode_walk(slot_b, step_b);
                return (Err(CoreError::InvalidSlot(slot_a)), rb);
            }
            (true, false) => {
                let ra = self.decode_walk(slot_a, step_a);
                return (ra, Err(CoreError::InvalidSlot(slot_b)));
            }
            (true, true) => {}
        }
        let ctx_size = self.info.ctx_size;
        let model = &self.model;
        let argmax_out = &self.argmax_out;
        let cost = &mut self.cost;
        let (sa, sb) = if slot_a < slot_b {
            let (left, right) = self.slots.split_at_mut(slot_b);
            (&mut left[slot_a], &mut right[0])
        } else {
            let (left, right) = self.slots.split_at_mut(slot_a);
            (&mut right[0], &mut left[slot_b])
        };
        let ctx_a = PairSlotCtx {
            slot_idx: slot_a,
            slot: &mut sa.slot,
            last: &mut sa.last,
            last_argmax: &mut sa.last_argmax,
            last_topk: &mut sa.last_topk,
            pending: &mut sa.pending,
            draft: sa.draft.as_mut(),
        };
        let ctx_b = PairSlotCtx {
            slot_idx: slot_b,
            slot: &mut sb.slot,
            last: &mut sb.last,
            last_argmax: &mut sb.last_argmax,
            last_topk: &mut sb.last_topk,
            pending: &mut sb.pending,
            draft: sb.draft.as_mut(),
        };
        let (mut ra, mut rb) = draft_round::run_walk_step_pair(
            model, argmax_out, ctx_size, ctx_a, step_a, ctx_b, step_b, cost,
        );
        if self.reuse_decode_prefix {
            if let Ok(ref oa) = ra
                && let Err(e) = self.record_decoded(slot_a, &oa.run)
            {
                ra = Err(e);
            }
            if let Ok(ref ob) = rb
                && let Err(e) = self.record_decoded(slot_b, &ob.run)
            {
                rb = Err(e);
            }
        }
        (ra, rb)
    }

    fn decode_walk_batch(
        &mut self,
        slots: Vec<(usize, WalkStep<'_>)>,
    ) -> Vec<Result<WalkOutcome, CoreError>> {
        if slots.len() <= 1 {
            return slots
                .into_iter()
                .map(|(s, st)| self.decode_walk(s, st))
                .collect();
        }
        if slots.len() == 2 {
            let mut it = slots.into_iter();
            let (sa, step_a) = it.next().expect("len 2");
            let (sb, step_b) = it.next().expect("len 2");
            let (ra, rb) = self.decode_walk_pair(sa, step_a, sb, step_b);
            return vec![ra, rb];
        }
        let n_slots = self.slots.len();
        // Validate every slot index is in bounds and distinct; fall back sequentially otherwise.
        let mut seen = Vec::with_capacity(slots.len());
        let mut valid_unique = true;
        for &(sid, _) in &slots {
            if sid >= n_slots || seen.contains(&sid) {
                valid_unique = false;
                break;
            }
            seen.push(sid);
        }
        if !valid_unique {
            return slots
                .into_iter()
                .map(|(s, st)| self.decode_walk(s, st))
                .collect();
        }

        // Sort by slot index so we can borrow disjoint `&mut SlotState` slices safely without unsafe.
        let n = slots.len();
        let mut indexed: Vec<(usize, usize, WalkStep<'_>)> = slots
            .into_iter()
            .enumerate()
            .map(|(orig_i, (sid, st))| (orig_i, sid, st))
            .collect();
        indexed.sort_by_key(|&(_, sid, _)| sid);

        let ctx_size = self.info.ctx_size;
        let model = &self.model;
        let argmax_out = &self.argmax_out;
        let cost = &mut self.cost;

        let mut ctxs: Vec<PairSlotCtx<'_>> = Vec::with_capacity(n);
        let mut steps: Vec<WalkStep<'_>> = Vec::with_capacity(n);
        let mut orig_order: Vec<usize> = Vec::with_capacity(n);
        {
            let mut rem = self.slots.as_mut_slice();
            let mut prev_end = 0usize;
            for (orig_i, sid, st) in indexed {
                let (_, tail) = rem.split_at_mut(sid - prev_end);
                let (head, rest) = tail.split_at_mut(1);
                let s = &mut head[0];
                ctxs.push(PairSlotCtx {
                    slot_idx: sid,
                    slot: &mut s.slot,
                    last: &mut s.last,
                    last_argmax: &mut s.last_argmax,
                    last_topk: &mut s.last_topk,
                    pending: &mut s.pending,
                    draft: s.draft.as_mut(),
                });
                steps.push(st);
                orig_order.push(orig_i);
                rem = rest;
                prev_end = sid + 1;
            }
        }

        let sorted_res =
            draft_round::run_walk_step_batch(model, argmax_out, ctx_size, ctxs, steps, cost);
        let mut out: Vec<Option<Result<WalkOutcome, CoreError>>> = (0..n).map(|_| None).collect();
        let mut slot_by_orig: Vec<usize> = vec![0; n];
        for (orig_i, res) in orig_order.into_iter().zip(sorted_res) {
            out[orig_i] = Some(res);
        }
        for (orig_i, sid) in seen.into_iter().enumerate() {
            slot_by_orig[orig_i] = sid;
        }
        let mut results: Vec<Result<WalkOutcome, CoreError>> =
            out.into_iter().map(|r| r.expect("filled")).collect();
        if self.reuse_decode_prefix {
            for (orig_i, res) in results.iter_mut().enumerate() {
                if let Ok(o) = res
                    && let Err(e) = self.record_decoded(slot_by_orig[orig_i], &o.run)
                {
                    *res = Err(e);
                }
            }
        }
        results
    }

    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
        let b = self.model.cx.backend().clone();
        let kit = self.model.kit.clone();
        let reuse_decode = self.reuse_decode_prefix;
        let tick = self.next_tick();
        let s = self.slot(slot)?;
        if let Some(d) = &mut s.draft {
            let _ = d.flush_commit(b.as_ref(), &mut s.slot);
        }
        if keep == Keep::Prefix && reuse_decode && !s.slot.failed && s.ckpts.policy().keep > 0 {
            let committed = (s.slot.len() as usize).saturating_sub(s.last_prefill_end as usize);
            if committed > 0
                && committed <= s.decoded_ids.len()
                && s.ledger.ids().len() == s.last_prefill_end as usize + s.decoded_ledger_len
            {
                if committed > s.decoded_ledger_len {
                    s.ledger
                        .extend(&s.decoded_ids[s.decoded_ledger_len..committed], &[]);
                    s.decoded_ledger_len = committed;
                }
                if s.ckpts.at(s.slot.len()).is_none() {
                    let mut batch = b.begin();
                    let save_res = s
                        .ckpts
                        .save_with_pin(&kit, &mut batch, &s.slot.store, false)
                        .map_err(backend_err)
                        .and_then(|outcome| {
                            if outcome.saved
                                && let Some(d) = &mut s.draft
                            {
                                d.on_ckpt_save_evicting(s.slot.len(), outcome.evicted, &mut batch)?;
                            }
                            Ok(())
                        })
                        .and_then(|()| b.wait(b.commit(batch)).map_err(backend_err));
                    if let Err(e) = save_res {
                        let _ = self.wipe(slot);
                        return Err(e);
                    }
                }
            }
        }
        let now = self.now();
        let s = self.slot(slot)?;
        s.last = None;
        s.last_argmax = None;
        s.last_topk = None;
        s.pending = None;
        s.media.clear();
        s.active = false;
        s.anchor_pos = None;
        s.prompt_len = None;
        s.decoded_ids.clear();
        s.decoded_ledger_len = 0;
        s.saw_thinking = false;
        s.thinking_end_pos = None;
        s.saved_thinking_ckpt = false;
        if let Some(d) = &mut s.draft {
            d.enabled = true;
        }
        if keep == Keep::Nothing || s.slot.failed {
            return self.wipe(slot);
        }
        s.last_used = tick;
        s.last_used_at = Some(now);
        // Keep::Prefix: when `reuse_decode_prefix` is false (default), only prefill-written rows
        // below the newest prefill checkpoint are ever reused or staged to disk (strict 0-ULP X1).
        plan_slot_disk_stage(&mut self.disk, slot, &self.slots[slot], reuse_decode);
        Ok(())
    }

    fn held(&self, slot: usize) -> u64 {
        self.slots.get(slot).map_or(0, |s| {
            if s.active {
                u64::from(s.slot.len()) + u64::from(s.pending.is_some())
            } else {
                u64::from(s.ckpts.newest())
            }
        })
    }

    fn keeps_prefix(&self) -> bool {
        self.policy.keep > 0
    }

    fn idle_touch(&mut self) {
        self.model.cx.backend().keep_alive();
    }

    fn idle_work(&mut self) -> IdleWork {
        // Per-slot safety: each slot owns an independent store, checkpoints, and drafter ring.
        // An idle slot whose `end(Keep::Prefix)` already flushed its GPU commits can safely stage
        // its immutable prefix files to disk while a peer slot is active; the per-slot check below
        // guards against staging any active, failed, or open slot.
        if self.disk.is_none() {
            return IdleWork::Nothing;
        }
        let kit = self.model.kit.clone();
        loop {
            let (slot, kind) = {
                let Some(tier) = self.disk.as_mut() else {
                    return IdleWork::Nothing;
                };
                match tier.next_stage() {
                    Some(next) => next,
                    None => return IdleWork::Nothing,
                }
            };
            let Some(s) = self.slots.get(slot) else {
                if let Some(tier) = self.disk.as_mut() {
                    tier.drop_stage(slot);
                }
                continue;
            };
            if s.active || s.slot.failed || s.slot.open_rows() != 0 {
                if let Some(tier) = self.disk.as_mut() {
                    tier.drop_stage(slot);
                }
                continue;
            }
            let tier = self.disk.as_mut().expect("checked");
            let size = match kind {
                FileKind::Tokens => s.ledger.ids().len().max(1) as u64 * 4,
                FileKind::Seg { start, end } => s
                    .slot
                    .store
                    .full_rows_bytes(end.saturating_sub(start) as u32),
                FileKind::Ck { pos } => match s.ckpts.at(pos as u32) {
                    Some(ck) => {
                        let d_bytes = s.draft.as_ref().map_or(0, SlotDraft::ckpt_ring_host_bytes);
                        32 + ck.host_bytes() + d_bytes
                    }
                    None => {
                        tier.skip();
                        continue;
                    }
                },
            };
            let queued = tier.queued();
            if queued > 0 && queued.saturating_add(size) > tier.stage_max() {
                return IdleWork::Blocked;
            }
            let payload: Result<Vec<u8>, String> = match kind {
                FileKind::Tokens => Ok(tier.tokens_bytes()),
                FileKind::Seg { start, end } => s
                    .slot
                    .store
                    .full_rows_to_host(&kit, start as u32, end.saturating_sub(start) as u32)
                    .map_err(|e| e.to_string()),
                FileKind::Ck { pos } => {
                    let pos_u32 = pos as u32;
                    let Some(ck) = s.ckpts.at(pos_u32) else {
                        tier.skip();
                        continue;
                    };
                    let ckpt_bytes = ck.to_host(&kit).map_err(|e| e.to_string());
                    ckpt_bytes.and_then(|cb| {
                        let drafter_bytes = match s.draft.as_ref() {
                            Some(d) if d.is_gpu() => match d.ckpt_ring_to_host(pos_u32) {
                                Ok(Some(db)) => Some(db),
                                Ok(None) => {
                                    return Err("missing drafter checkpoint ring".to_owned());
                                }
                                Err(e) => return Err(e.to_string()),
                            },
                            _ => None,
                        };
                        Ok(encode_ckpt_file(pos_u32, &cb, drafter_bytes.as_deref()))
                    })
                }
            };
            match payload {
                Ok(bytes) => tier.submit(bytes),
                Err(_) => tier.skip(),
            }
            return IdleWork::Did;
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use dflash::config::{Pin, admit_config};
    use dflash::testkit::tiny::{config_json, random_tensors};
    use dflash::{DeviceWeights, GpuDrafter, GpuRing, Kit as DfKit};
    use gpu_rt::{Backend, Elem, MetalBackend, ScratchPool, metal};
    use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
    use model_common::{Cx, WeightSource};
    use model_inkling2::ckpt::Policy;
    use model_inkling2::taps::target_facts;
    use model_inkling2::tentative::prefill_with_ring;
    use model_inkling2::twin::TextConfig;
    use model_inkling2::{Input, Logits, Model, ModelOpts};
    use ops::Ops;
    use safetensors_mmap::Shard;

    use super::*;

    struct FixtureSrc {
        plains: HashMap<String, model_common::source::PlainTensor>,
    }

    impl WeightSource for FixtureSrc {
        fn plain(&self, name: &str) -> Option<model_common::source::PlainTensor> {
            self.plains.get(name).cloned()
        }
    }

    fn load_tiny_model_and_drafter() -> (Model<MetalBackend>, Arc<GpuDrafter<MetalBackend>>) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = root.join("fixtures/inkling2");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("inkling2_tiny.json")).unwrap())
                .unwrap();
        let cfg = TextConfig::from_json(&meta["config"]["text_config"]).unwrap();
        let sh = Shard::open(&dir.join("inkling2_tiny_weights.safetensors")).unwrap();
        let mut plains = HashMap::new();
        for t in sh.tensors() {
            plains.insert(
                t.name.clone(),
                model_common::source::PlainTensor {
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
        let m = Model::load(
            cfg,
            &FixtureSrc { plains },
            cx,
            ModelOpts {
                kv: Elem::BF16,
                act: Elem::F16,
            },
        )
        .unwrap();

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
            sliding_window: 16,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            block_size: 8,
            conv_group: 16,
            selector_rank: 8,
            selector_top_k: 4,
        };
        let cfg_bytes = serde_json::to_vec(&config_json(&pin, &facts)).unwrap();
        let dcfg = admit_config(&cfg_bytes, &pin, &facts).expect("admit tiny drafter");
        let bits: HashMap<String, Vec<u16>> = random_tensors(&dcfg, 909)
            .into_iter()
            .map(|(n, _, b)| (n, b))
            .collect();
        let w = DeviceWeights::from_bits(m.cx.backend().as_ref(), &dcfg, |name| bits[name].clone())
            .expect("upload tiny drafter");
        let kit = DfKit::new(Arc::clone(&m.cx.ops));
        (m, Arc::new(GpuDrafter::new(kit, dcfg, w)))
    }

    fn ring_bytes(ring: &GpuRing<MetalBackend>, drafter: &GpuDrafter<MetalBackend>) -> Vec<u8> {
        ring.to_host(&drafter.kit).unwrap()
    }

    #[test]
    fn prefill_skips_expired_taps_and_preserves_ring_at_all_boundaries() {
        let (model, drafter) = load_tiny_model_and_drafter();
        let vocab = model.cfg.unpadded_vocab as u32;
        let anchor_tok = vocab - 5;
        // Build a 160-token prompt avoiding `anchor_tok` except at index 20 (anchor_pos = 21? No,
        // `compute_anchor_pos` returns index of `anchor_tok`, so place it at index 20 -> ap = 20).
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut prompt: Vec<u32> = (0..160)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % u64::from(vocab - 10)) as u32
            })
            .collect();
        prompt[20] = anchor_tok;

        let policy = Policy { grid: 64, keep: 4 };
        let mut core = InklingCore::with_drafter(
            model,
            256,
            1,
            vocab,
            vec![vocab - 1],
            policy,
            Arc::clone(&drafter),
        )
        .unwrap()
        .with_anchor_token(Some(anchor_tok));

        // Untrimmed reference: run `prefill_with_ring` on every 7-token slice and snapshot ring at
        // anchor (20), grid (64, 128), and prompt end (160).
        let mut ref_slot = core.model.new_slot(256).unwrap();
        let mut ref_ring = drafter.new_ring().unwrap();
        let mut want_ckpts: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut ref_pos = 0usize;
        let mut ref_last_logits = Vec::new();
        for ch in prompt.chunks(7) {
            let mut rest = ch;
            while !rest.is_empty() {
                let mut step = (policy.grid as usize) - (ref_pos % policy.grid as usize);
                if 20 > ref_pos {
                    step = step.min(20 - ref_pos);
                }
                let (piece, tail) = rest.split_at(step.min(rest.len()));
                let want = if ref_pos + piece.len() == prompt.len() {
                    Logits::Last
                } else {
                    Logits::None
                };
                let out = prefill_with_ring(
                    &core.model,
                    &mut ref_slot,
                    &Input::text(piece),
                    want,
                    &drafter,
                    &mut ref_ring,
                )
                .unwrap();
                ref_pos += piece.len();
                if let Some(v) = out {
                    let mut bytes = vec![0u8; v.bytes() as usize];
                    core.model
                        .cx
                        .backend()
                        .read(&v.buf, v.offset, &mut bytes)
                        .unwrap();
                    ref_last_logits = bytes;
                }
                if ref_pos == 20 || ref_pos.is_multiple_of(64) || ref_pos == prompt.len() {
                    want_ckpts.insert(ref_pos as u32, ring_bytes(&ref_ring, &drafter));
                }
                rest = tail;
            }
        }
        let want_final_ring = ring_bytes(&ref_ring, &drafter);

        // Run InklingCore in SLICE_BUSY-style 7-token slices (last = false until the end).
        assert_eq!(core.begin(0, &prompt).unwrap(), 0);
        let slices: Vec<&[u32]> = prompt.chunks(7).collect();
        for (i, sl) in slices.iter().enumerate() {
            core.prefill(0, sl, i + 1 == slices.len()).unwrap();
        }

        // Verify saved checkpoint rings at anchor (20) and grids (64, 128), plus final ring (160).
        {
            let sd = core.slots[0].draft.as_ref().unwrap();
            for ck in [20u32, 64, 128] {
                let got_ck = sd.ckpt_ring_to_host(ck).unwrap().expect("ckpt ring exists");
                assert_eq!(
                    got_ck, want_ckpts[&ck],
                    "drafter checkpoint ring mismatch at pos {ck}"
                );
            }
            let SlotDraftKind::Gpu { ring, .. } = &sd.kind else {
                panic!("expected GPU drafter");
            };
            assert_eq!(ring.base(), ref_ring.base());
            assert_eq!(ring.len(), ref_ring.len());
            assert_eq!(
                ring_bytes(ring, &drafter),
                want_final_ring,
                "final active drafter ring mismatch"
            );
        }
        let got_last = core.slots[0].last.as_ref().unwrap();
        let mut got_last_bytes = vec![0u8; got_last.bytes() as usize];
        core.model
            .cx
            .backend()
            .read(&got_last.buf, got_last.offset, &mut got_last_bytes)
            .unwrap();
        assert_eq!(got_last_bytes, ref_last_logits, "final logits mismatch");

        // End keeping prefix, then begin a follow-up prompt sharing the 128-token prefix and verify
        // restored + extended ring at 160 matches bit-for-bit.
        core.end(0, Keep::Prefix).unwrap();
        assert_eq!(core.begin(0, &prompt).unwrap(), 128);
        core.prefill(0, &prompt[128..], true).unwrap();
        let SlotDraftKind::Gpu { ring, .. } = &core.slots[0].draft.as_ref().unwrap().kind else {
            panic!("expected GPU drafter");
        };
        assert_eq!(
            ring_bytes(ring, &drafter),
            want_final_ring,
            "post-restore drafter ring mismatch"
        );
    }
}
