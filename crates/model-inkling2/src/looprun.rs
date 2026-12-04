//! The visit schedule: the prelude, the looped core three times, the tail.
//!
//! ```text
//! prelude  v0..v5   layers 0..core_start                  → (x_p, blocks_p)
//! pass 1   v6..v17  the core from (x_p, blocks_p), no messages
//! pass 2,3          bank = (the previous pass's core blocks after its first, rms(its output));
//! restart from (x_p, blocks_p); every core layer reads messages from the bank
//! tail     v42..v47 layers core_end.. from the last pass
//! ```
//!
//! Passes share weights, not state: visit `v` has its own K/V and tails in the store. The block stack is kept as one
//! buffer `[4][rows][d]`; a restart only resets its count to the prelude's (later passes overwrite the slots above),
//! so the bank's blocks are copied out first.

use gpu_rt::{Backend, Elem, View};
use model_common::{ModelError, Phase, Result};

use crate::layer::{Bank, Fwd, Layer, RMS_EPS, SlotSlice, Stream};
use crate::small;
use crate::store::Store;
use crate::twin::TextConfig;

/// One visit: its index (0..48), its layer, and its pass of the core (`None` outside the core).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub index: usize,
    pub layer: usize,
    pub pass: Option<usize>,
}

impl Visit {
    /// Passes 2 and 3 read messages.
    pub fn messages(&self) -> bool {
        self.pass.is_some_and(|p| p > 0)
    }
}

/// Every visit in order (§5.1): `v0–v5` prelude, three passes over layers 6–17, `v42–v47` tail for Inkling 2 Mini.
pub fn schedule(cfg: &TextConfig) -> Vec<Visit> {
    let mut out = Vec::new();
    let mut push = |layer, pass| {
        let index = out.len();
        out.push(Visit { index, layer, pass });
    };
    for l in 0..cfg.core_start {
        push(l, None);
    }
    for p in 0..cfg.passes {
        for l in cfg.core_start..cfg.core_end {
            push(l, Some(p));
        }
    }
    for l in cfg.core_end..cfg.layers {
        push(l, None);
    }
    out
}

/// The buffers of one forward besides the stream: the prelude's output and block count, and the bank.
pub struct LoopBufs<B: Backend> {
    /// F32 `[rows][d]`.
    pub xp: gpu_rt::View<B>,
    pub bank: Bank<B>,
}

/// Where taps are read (T20): visit ids whose input stream is copied out, before the visit runs.
pub trait TapSink<B: Backend> {
    /// Called with visit `v`'s input stream `x` (F32 `[rows][d]`) when the forward reaches it.
    fn tap(&mut self, batch: &mut B::Batch, v: usize, x: &gpu_rt::View<B>) -> Result<()>;
}

/// Returns `true` when 2-stage split-commit decode encode overlap is enabled
/// (`IK_DECODE_SPLIT_COMMIT != "0"`, enabled by default).
pub fn decode_split_commit_enabled() -> bool {
    std::env::var("IK_DECODE_SPLIT_COMMIT").as_deref() != Ok("0")
}

/// Runs every visit of `visits` over `s`. Prefill commits and waits after each visit so the scratch pool is reused per
/// visit (staying within `SCRATCH_TEXT`); decode stays in one batch (or two overlapped batches when split-commit is
/// enabled and `early_tickets` is provided).
#[allow(clippy::too_many_arguments)]
pub fn run<B: Backend>(
    cfg: &TextConfig,
    layers: &[Layer<B>],
    visits: &[Visit],
    f: &Fwd<'_, B>,
    batch: &mut B::Batch,
    store: &mut Store<B>,
    s: &mut Stream<B>,
    lb: &mut LoopBufs<B>,
    taps: Option<&mut dyn TapSink<B>>,
    early_tickets: Option<&mut Vec<B::Ticket>>,
) -> Result<()> {
    let mut one = [SlotSlice {
        store,
        row_off: 0,
        rows: f.rows,
        pos0: f.pos0,
        tree: f.tree,
        tree_depths: f.tree_depths,
    }];
    run_slots(
        cfg,
        layers,
        visits,
        f,
        batch,
        &mut one,
        s,
        lb,
        taps,
        early_tickets,
    )
}

/// [`run`] generalized over one or more disjoint per-slot row slices (`sum(sl.rows) == f.rows`, Tier 2).
#[allow(clippy::too_many_arguments)]
pub fn run_slots<B: Backend>(
    cfg: &TextConfig,
    layers: &[Layer<B>],
    visits: &[Visit],
    f: &Fwd<'_, B>,
    batch: &mut B::Batch,
    slot_slices: &mut [SlotSlice<'_, B>],
    s: &mut Stream<B>,
    lb: &mut LoopBufs<B>,
    mut taps: Option<&mut dyn TapSink<B>>,
    mut early_tickets: Option<&mut Vec<B::Ticket>>,
) -> Result<()> {
    let ops = &f.cx.ops;
    let b = f.cx.backend();
    let d = layers[0].d;
    let nd = u64::from(f.rows) * u64::from(d);
    let ncore = cfg.core_end.saturating_sub(cfg.core_start);
    let can_batch_pass = f.phase == Phase::Decode
        && !f.cx.tracing()
        && d.is_multiple_of(4)
        && d <= 8192
        && (1..=12).contains(&ncore)
        && (cfg.core_start..cfg.core_end).all(|l| layers[l].gates.is_some());
    let mut pass_msgs: Option<(View<B>, View<B>)> = None;
    let mut nbp = 0u32;
    let pipeline_prefill = f.phase == Phase::Prefill && !f.cx.tracing();
    let split_decode = f.phase == Phase::Decode
        && !f.cx.tracing()
        && early_tickets.is_some()
        && decode_split_commit_enabled();
    let mut prev_ticket: Option<B::Ticket> = None;
    for vis in visits {
        if vis.pass == Some(0) && vis.layer == cfg.core_start {
            // End of the prelude: swap `s.x` into `lb.xp` with zero GPU copy!
            // The first visit of every pass reads `&lb.xp` and writes into `&s.x`, keeping `lb.xp` intact.
            std::mem::swap(&mut s.x, &mut lb.xp);
            nbp = s.nb;
        }
        if vis.messages() && vis.layer == cfg.core_start {
            // Bank of the pass just finished, then restart from the prelude (zero copy of `lb.xp`).
            let nbank = s.nb.checked_sub(nbp + 1).ok_or_else(|| {
                ModelError::Shape(format!(
                    "the core holds no block of its own ({} blocks, {nbp} from the prelude)",
                    s.nb
                ))
            })?;
            if can_batch_pass {
                let q_alls: Vec<&View<B>> = (cfg.core_start..cfg.core_end)
                    .map(|l| &layers[l].gates.as_ref().expect("checked").q_all)
                    .collect();
                let bstack = if nbank > 0 {
                    s.stack
                        .slice(u64::from(nbp + 1) * nd, u64::from(nbank) * nd)
                } else {
                    s.stack.slice(0, nd)
                };
                let m3_all = f.cx.scratch(batch, Elem::F32, ncore as u64 * 3 * nd)?;
                let mm_all = f.cx.scratch(batch, Elem::F32, ncore as u64 * nd)?;
                let scale = (1.0 / f64::from(d).sqrt()) as f32;
                small::pass_messages(
                    f.kit, batch, &bstack, nbank, &s.x, &q_alls, f.rows, d, scale, RMS_EPS,
                    &m3_all, &mm_all,
                )?;
                pass_msgs = Some((m3_all, mm_all));
                s.nb = nbp;
            } else {
                pass_msgs = None;
                if d.is_multiple_of(4) && d <= 8192 {
                    ops.copy(batch, &s.x, &lb.bank.part)?;
                    lb.bank.part_raw = true;
                } else {
                    ops.rms_norm(batch, &s.x, f.rows, d, None, RMS_EPS, &lb.bank.part)?;
                    lb.bank.part_raw = false;
                }
                if nbank > 0 {
                    let from = s
                        .stack
                        .slice(u64::from(nbp + 1) * nd, u64::from(nbank) * nd);
                    let to = lb.bank.stack.slice(0, u64::from(nbank) * nd);
                    ops.copy(batch, &from, &to)?;
                }
                lb.bank.nb = nbank;
                s.nb = nbp;
            }
        }
        if vis.pass.is_none() {
            pass_msgs = None;
        }
        let x_in = if vis.pass.is_some() && vis.layer == cfg.core_start {
            &lb.xp
        } else {
            &s.x
        };
        if let Some(t) = taps.as_deref_mut() {
            t.tap(batch, vis.index, x_in)?;
        }
        let bank = (vis.messages() && pass_msgs.is_none()).then_some(&lb.bank);
        let pre_views = if vis.messages()
            && let Some((m3_all, mm_all)) = &pass_msgs
        {
            let li = (vis.layer - cfg.core_start) as u64;
            Some((m3_all.slice(li * 3 * nd, 3 * nd), mm_all.slice(li * nd, nd)))
        } else {
            None
        };
        let tail_trim = if vis.index + 1 == visits.len()
            && taps.is_none()
            && slot_slices.len() == 1
            && f.phase == Phase::Prefill
            && !f.cx.tracing()
        {
            f.last_visit_trim
        } else {
            None
        };
        layers[vis.layer].visit_slots_io_with_trim(
            f,
            batch,
            slot_slices,
            vis.index,
            x_in,
            &s.x,
            &s.stack,
            &mut s.nb,
            bank,
            pre_views.as_ref().map(|(a, b)| (a, b)),
            tail_trim,
        )?;
        if f.phase == Phase::Prefill {
            let done = std::mem::replace(batch, b.begin());
            if pipeline_prefill {
                let ticket = b.commit(done);
                if let Some(prev) = prev_ticket.replace(ticket) {
                    b.wait(prev)?;
                }
            } else {
                b.wait(b.commit(done))?;
            }
        } else if split_decode
            && vis.index == 11
            && let Some(tickets) = early_tickets.as_deref_mut()
        {
            let done = std::mem::replace(batch, b.begin());
            tickets.push(b.commit(done));
        }
    }
    if let Some(prev) = prev_ticket {
        b.wait(prev)?;
    }
    Ok(())
}
