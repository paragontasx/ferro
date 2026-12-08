//! Per-request turn state machine on the engine thread.
//!
//! Owns one active request's prompt cursor, generated token history (`prior`),
//! token budget, cancel flag, `Chooser`, `OutputMachine`, timings, and event
//! sender. `step_decode` is written over `Run`s of `1..=K` tokens so E6
//! speculative decoding plugs in behind `Core::decode` without changing `Turn`.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use chat::sampler::Sampler;
use chat::types::{ApiError, Event, Finish, Next};
use tokio::sync::mpsc::UnboundedSender;

use crate::metrics::{CancelPhase, FailPhase, Metrics};
use crate::sched::JobRequest;
use crate::seam::{Chooser, Core, CoreError, Row, Step, Walk, WalkNext, WalkStep};

/// Output state machine interface driven per token on the engine thread (§8.1, §10.2).
///
/// Decouples T8 from `chat::output::Output` (built in parallel in T6) while
/// matching its exact methods and semantics.
pub trait OutputMachine: Send {
    /// Tell the engine thread whether to let the model choose freely, force an
    /// exact token id (`tool_choice`), or stop.
    fn next(&self) -> Next;

    /// Deliver one decided token id to the output machine and return any events
    /// ready to emit.
    fn push(&mut self, id: u32) -> Vec<Event>;

    /// Flush any held gates and emit the terminal `Event::End(...)` for `finish`.
    fn finish(&mut self, finish: Finish) -> Vec<Event>;

    /// Generated tokens delivered to the output machine (excludes the token that
    /// ended the turn, §6.4).
    fn completion_tokens(&self) -> u64;

    /// Tokens generated while the reasoning channel was open (§6.4).
    fn reasoning_tokens(&self) -> u64;

    /// True once the output machine has terminated (either naturally via `push`
    /// or explicitly via `finish`).
    fn ended(&self) -> bool {
        self.next() == Next::End
    }

    /// Highest soft thinking landing stage reached so far (`"warn1"`, `"warn2"`, or `"closed"`).
    fn think_landing_stage(&self) -> Option<&'static str> {
        None
    }
}

/// [`Chooser`] implementation backed by [`chat::sampler::Sampler`] (§9.1–§9.2, E4-D9).
///
/// Uses `Row::argmax()` on the plain-greedy path (4-byte GPU readback, zero
/// masking) and `Row::logits()` + `Sampler::choose_from_logits` otherwise.
#[derive(Clone, Debug)]
pub struct SamplerChooser {
    sampler: Sampler,
}

impl SamplerChooser {
    pub fn new(sampler: Sampler) -> Self {
        Self { sampler }
    }

    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }
}

impl Chooser for SamplerChooser {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        if self.sampler.is_plain_greedy() {
            row.argmax()
        } else {
            if let Some(pairs) = row.topk()
                && let Some(id) = self.sampler.try_choose_from_topk_with_stats(
                    pos,
                    prior,
                    pairs,
                    row.topk_stats(),
                )
            {
                return Ok(id);
            }
            let logits = row.logits()?;
            Ok(self.sampler.choose_from_logits(pos, prior, logits))
        }
    }

    fn draft_hint(&self) -> Option<&Sampler> {
        Some(&self.sampler)
    }
}

/// Timings and usage breakdown emitted when a turn completes normally (§6.4, §5.5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurnTimings {
    pub wait_ms: f64,
    pub prompt_n: u64,
    pub cached_n: u64,
    pub prompt_ms: f64,
    pub predicted_n: u64,
    pub predicted_ms: f64,
    pub reasoning_tokens: u64,
    pub forced_tokens: u64,
    pub draft_n: u64,
    pub draft_accepted_n: u64,
    pub slot_id: usize,
    pub think_landing_stage: Option<&'static str>,
}

/// Events streamed from the engine thread to the HTTP handler for one active request.
#[derive(Clone, Debug, PartialEq)]
pub enum TurnEvent {
    /// Incremental output event from [`OutputMachine`].
    Output(Event),
    /// Normal completion (`stop`, `length`, or `tool_calls`) with final timings.
    Done {
        finish: Finish,
        timings: TurnTimings,
    },
    /// Terminal error after slot grant (`500 engine_error` or `503 shutting_down`).
    Error(ApiError),
}

/// Execution phase of an active [`Turn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurnPhase {
    Prefilling,
    Decoding,
}

/// Outcome of one [`Turn::step_decode`] call on the engine thread.
#[derive(Debug)]
pub enum TurnStepResult {
    /// Turn remains active; `fed_tokens` are the tokens accepted in this step.
    Continue { fed_tokens: Vec<u32> },
    /// Turn reached a normal finish; caller must release the slot and emit `Done`.
    Finished {
        finish: Finish,
        timings: TurnTimings,
        prompt_tokens: u64,
        completion_tokens: u64,
    },
    /// Backend returned an error; caller must reset the slot and emit `engine_error`.
    CoreErr(CoreError),
}

/// Active request state living on the engine thread (§10.2).
pub struct Turn {
    id: String,
    prompt: Vec<u32>,
    prompt_cursor: usize,
    cached_tokens: usize,
    prefill_computed: u64,
    /// Cached prompt tokens already credited to `prefill_tokens_cached` ([`Self::take_cached_credit`]).
    cached_credited: u64,
    budget: u32,
    generated: Vec<u32>,
    forced_tokens: u64,
    draft_n: u64,
    draft_accepted_n: u64,
    enable_drafter: bool,
    cancel: Arc<AtomicBool>,
    chooser: Box<dyn Chooser + Send>,
    output: Box<dyn OutputMachine>,
    tx: UnboundedSender<TurnEvent>,
    enqueued_at: Instant,
    started_at: Instant,
    prefill_done_at: Option<Instant>,
    slot_id: usize,
}

impl Turn {
    /// Construct a new active turn once a slot has been granted and `Core::begin` succeeded.
    pub fn new(
        job: JobRequest,
        slot_id: usize,
        cached_tokens: usize,
        enqueued_at: Instant,
        started_at: Instant,
        cancel: Arc<AtomicBool>,
        tx: UnboundedSender<TurnEvent>,
    ) -> Self {
        let prompt_len = job.prompt.len();
        let cached = cached_tokens.min(prompt_len);
        let prefill_done_at = if cached >= prompt_len {
            Some(started_at)
        } else {
            None
        };
        Self {
            id: job.id,
            prompt: job.prompt,
            prompt_cursor: cached,
            cached_tokens: cached,
            prefill_computed: 0,
            cached_credited: 0,
            budget: job.budget,
            generated: Vec::new(),
            forced_tokens: 0,
            draft_n: 0,
            draft_accepted_n: 0,
            enable_drafter: job.enable_drafter,
            cancel,
            chooser: job.chooser,
            output: job.output,
            tx,
            enqueued_at,
            started_at,
            prefill_done_at,
            slot_id,
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn slot_id(&self) -> usize {
        self.slot_id
    }

    pub fn prompt(&self) -> &[u32] {
        &self.prompt
    }

    pub fn phase(&self) -> TurnPhase {
        if self.prefill_done_at.is_none() {
            TurnPhase::Prefilling
        } else {
            TurnPhase::Decoding
        }
    }

    pub fn is_prefilling(&self) -> bool {
        self.prefill_done_at.is_none()
    }

    /// True if the client disconnected or explicitly cancelled the turn.
    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.tx.is_closed()
    }

    /// Compute the next prompt slice range and whether it is the final chunk.
    pub fn next_prefill_chunk(&self, chunk_size: usize) -> (Range<usize>, bool) {
        let step = chunk_size.max(1);
        let start = self.prompt_cursor;
        let end = (start + step).min(self.prompt.len());
        let last = end >= self.prompt.len();
        (start..end, last)
    }

    /// Record completion of a prefill chunk; returns total prefill tokens computed for this turn.
    pub fn on_prefill_chunk_done(&mut self, chunk_len: usize, is_last: bool) -> u64 {
        self.prompt_cursor = (self.prompt_cursor + chunk_len).min(self.prompt.len());
        self.prefill_computed = self.prefill_computed.saturating_add(chunk_len as u64);
        if is_last {
            self.prefill_done_at = Some(Instant::now());
        }
        self.prefill_computed
    }

    /// Cached prompt tokens newly due to the `prefill_tokens_cached` counter since the last call.
    ///
    /// Pro rata over the prefill so the "with cache" rate is smooth rather than one spike at
    /// admission: with `todo = prompt_len - cached` tokens to compute and `done` computed so far,
    /// `floor(cached * done / todo)` is due; once prefill is finished (or there was nothing to
    /// compute) all `cached` is due. Call it at admission and after each finished chunk; the sum
    /// of what it returns over a finished prefill is exactly `cached_n`.
    pub fn take_cached_credit(&mut self) -> u64 {
        let cached = self.cached_tokens as u64;
        let todo = (self.prompt.len() as u64).saturating_sub(cached);
        let due = cached_credit_due(cached, todo, self.prefill_computed, !self.is_prefilling());
        let delta = due.saturating_sub(self.cached_credited);
        self.cached_credited = self.cached_credited.max(due);
        delta
    }

    /// Metrics [`CancelPhase`] corresponding to this turn's current progress.
    pub fn cancel_phase(&self) -> CancelPhase {
        if self.is_prefilling() {
            CancelPhase::Prefilling {
                computed_tokens: self.prefill_computed,
            }
        } else {
            CancelPhase::Decoding {
                prompt_tokens: self.prompt.len() as u64,
            }
        }
    }

    /// Metrics [`FailPhase`] corresponding to this turn's current progress.
    pub fn fail_phase(&self) -> FailPhase {
        if self.is_prefilling() {
            FailPhase::Prefilling {
                computed_tokens: self.prefill_computed,
            }
        } else {
            FailPhase::Decoding {
                prompt_tokens: self.prompt.len() as u64,
            }
        }
    }

    /// Send a terminal event directly to the handler channel (used on `Done` / `Error`).
    pub fn send_event(&self, ev: TurnEvent) {
        let _ = self.tx.send(ev);
    }

    fn build_timings(&self) -> TurnTimings {
        let now = Instant::now();
        let wait_ms = self
            .started_at
            .saturating_duration_since(self.enqueued_at)
            .as_secs_f64()
            * 1000.0;
        let prompt_ms = self.prefill_done_at.map_or(0.0, |done| {
            done.saturating_duration_since(self.started_at)
                .as_secs_f64()
                * 1000.0
        });
        let predicted_ms = self.prefill_done_at.map_or(0.0, |done| {
            now.saturating_duration_since(done).as_secs_f64() * 1000.0
        });
        TurnTimings {
            wait_ms,
            prompt_n: self.prompt.len() as u64,
            cached_n: self.cached_tokens as u64,
            prompt_ms,
            predicted_n: self.output.completion_tokens(),
            predicted_ms,
            reasoning_tokens: self.output.reasoning_tokens(),
            forced_tokens: self.forced_tokens,
            draft_n: self.draft_n,
            draft_accepted_n: self.draft_accepted_n,
            slot_id: self.slot_id,
            think_landing_stage: self.output.think_landing_stage(),
        }
    }

    /// Whether this request permits speculative drafting (`enable_drafter`).
    pub fn enable_drafter(&self) -> bool {
        self.enable_drafter
    }

    /// True when this turn is ready to execute a free-token `Core::decode_walk` step (not ended,
    /// not budget-exhausted, and not waiting to feed a forced token).
    pub fn ready_for_free_walk(&self) -> bool {
        !self.output.ended()
            && matches!(self.output.next(), Next::Free)
            && self.budget > 0
            && self.output.completion_tokens() < u64::from(self.budget)
            && self.generated.len() < self.budget as usize
    }

    /// Execute one batched 2-slot decode step across `turn_a` and `turn_b` when both are in
    /// `Next::Free` (`ready_for_free_walk`), sharing one GPU weight read across both turns (Tier 2).
    pub fn step_decode_pair(
        turn_a: &mut Self,
        turn_b: &mut Self,
        core: &mut dyn Core,
        metrics: &Metrics,
    ) -> (TurnStepResult, TurnStepResult) {
        let pos_a = turn_a.generated.len() as u64;
        let base_a = turn_a.generated.len();
        let pos_b = turn_b.generated.len() as u64;
        let base_b = turn_b.generated.len();
        let (out_a, out_b, ended_a, hit_len_a, extra_a, fed_a, ended_b, hit_len_b, extra_b, fed_b) = {
            let mut walk_a = TurnWalk {
                output: turn_a.output.as_mut(),
                tx: &turn_a.tx,
                metrics,
                cancel: &turn_a.cancel,
                budget: turn_a.budget,
                base_generated: base_a,
                extra_generated: Vec::new(),
                fed_tokens: Vec::new(),
                ended: None,
                hit_length: false,
            };
            let mut walk_b = TurnWalk {
                output: turn_b.output.as_mut(),
                tx: &turn_b.tx,
                metrics,
                cancel: &turn_b.cancel,
                budget: turn_b.budget,
                base_generated: base_b,
                extra_generated: Vec::new(),
                fed_tokens: Vec::new(),
                ended: None,
                hit_length: false,
            };
            let step_a = WalkStep {
                chooser: turn_a.chooser.as_ref(),
                prior: &turn_a.generated,
                pos: pos_a,
                draft: turn_a.enable_drafter,
                walk: &mut walk_a,
            };
            let step_b = WalkStep {
                chooser: turn_b.chooser.as_ref(),
                prior: &turn_b.generated,
                pos: pos_b,
                draft: turn_b.enable_drafter,
                walk: &mut walk_b,
            };
            let (oa, ob) = core.decode_walk_pair(turn_a.slot_id, step_a, turn_b.slot_id, step_b);
            (
                oa,
                ob,
                walk_a.ended,
                walk_a.hit_length,
                walk_a.extra_generated,
                walk_a.fed_tokens,
                walk_b.ended,
                walk_b.hit_length,
                walk_b.extra_generated,
                walk_b.fed_tokens,
            )
        };
        let ra = turn_a.finish_free_walk(out_a, extra_a, fed_a, ended_a, hit_len_a, metrics);
        let rb = turn_b.finish_free_walk(out_b, extra_b, fed_b, ended_b, hit_len_b, metrics);
        (ra, rb)
    }

    /// Execute one batched N-slot decode step across `turns` (`2..=16` active `Next::Free` turns),
    /// sharing one GPU weight read across all slots in `turns`.
    pub fn step_decode_batch(
        turns: &mut [&mut Self],
        core: &mut dyn Core,
        metrics: &Metrics,
    ) -> Vec<TurnStepResult> {
        struct SlotMeta<'a> {
            slot_id: usize,
            chooser: &'a dyn Chooser,
            prior: &'a [u32],
            pos: u64,
            draft: bool,
        }
        struct WalkFinish {
            ended: Option<Option<Finish>>,
            hit_length: bool,
            extra: Vec<u32>,
            fed: Vec<u32>,
        }
        let n = turns.len();
        let (outcomes, walk_fin) = {
            let mut meta: Vec<SlotMeta<'_>> = Vec::with_capacity(n);
            let mut walks: Vec<TurnWalk<'_>> = Vec::with_capacity(n);
            for t in turns.iter_mut() {
                let pos = t.generated.len() as u64;
                let base = t.generated.len();
                meta.push(SlotMeta {
                    slot_id: t.slot_id,
                    chooser: t.chooser.as_ref(),
                    prior: t.generated.as_slice(),
                    pos,
                    draft: t.enable_drafter,
                });
                walks.push(TurnWalk {
                    output: t.output.as_mut(),
                    tx: &t.tx,
                    metrics,
                    cancel: &t.cancel,
                    budget: t.budget,
                    base_generated: base,
                    extra_generated: Vec::new(),
                    fed_tokens: Vec::new(),
                    ended: None,
                    hit_length: false,
                });
            }
            let steps: Vec<(usize, WalkStep<'_>)> = meta
                .into_iter()
                .zip(walks.iter_mut())
                .map(|(m, walk)| {
                    (
                        m.slot_id,
                        WalkStep {
                            chooser: m.chooser,
                            prior: m.prior,
                            pos: m.pos,
                            draft: m.draft,
                            walk,
                        },
                    )
                })
                .collect();
            let outcomes = core.decode_walk_batch(steps);
            let walk_fin: Vec<WalkFinish> = walks
                .into_iter()
                .map(|w| WalkFinish {
                    ended: w.ended,
                    hit_length: w.hit_length,
                    extra: w.extra_generated,
                    fed: w.fed_tokens,
                })
                .collect();
            (outcomes, walk_fin)
        };
        turns
            .iter_mut()
            .zip(outcomes)
            .zip(walk_fin)
            .map(|((t, out), wf)| {
                t.finish_free_walk(out, wf.extra, wf.fed, wf.ended, wf.hit_length, metrics)
            })
            .collect()
    }

    fn finish_free_walk(
        &mut self,
        outcome: Result<crate::seam::WalkOutcome, CoreError>,
        extra_generated: Vec<u32>,
        fed_tokens: Vec<u32>,
        ended: Option<Option<Finish>>,
        hit_length: bool,
        metrics: &Metrics,
    ) -> TurnStepResult {
        let outcome = match outcome {
            Ok(o) => o,
            Err(e) => return TurnStepResult::CoreErr(e),
        };
        metrics.on_spec_round(
            outcome.spec.rounds,
            outcome.spec.drafted,
            outcome.spec.accepted,
        );
        self.draft_n = self.draft_n.saturating_add(outcome.spec.drafted);
        self.draft_accepted_n = self.draft_accepted_n.saturating_add(outcome.spec.accepted);
        self.generated.extend(extra_generated);

        if let Some(observed_end) = ended {
            if let Some(finish) = observed_end {
                let timings = self.build_timings();
                return TurnStepResult::Finished {
                    finish,
                    timings,
                    prompt_tokens: self.prompt.len() as u64,
                    completion_tokens: self.output.completion_tokens(),
                };
            }
            return self.emit_finish(Finish::Stop, metrics);
        }
        if hit_length {
            return self.emit_finish(Finish::Length, metrics);
        }
        TurnStepResult::Continue { fed_tokens }
    }

    fn emit_finish(&mut self, default_finish: Finish, metrics: &Metrics) -> TurnStepResult {
        let before = self.output.completion_tokens();
        let tail = self.output.finish(default_finish);
        let after = self.output.completion_tokens();
        let delta = after.saturating_sub(before);
        if delta > 0 {
            metrics.on_tokens_generated(delta);
        }

        let mut finish = default_finish;
        for ev in tail {
            if let Event::End(f) = ev {
                finish = f;
            }
            let _ = self.tx.send(TurnEvent::Output(ev));
        }

        let timings = self.build_timings();
        let completion_tokens = self.output.completion_tokens();
        TurnStepResult::Finished {
            finish,
            timings,
            prompt_tokens: self.prompt.len() as u64,
            completion_tokens,
        }
    }

    /// Execute one decode decision on `core` and advance the output state machine (§10.2).
    ///
    /// Consumes a `Run` of `1..=K` tokens in order; if the output machine ends
    /// or the token budget is reached mid-run, stops immediately and discards all
    /// subsequent tokens in the run (not counted, not pushed, not sent).
    pub fn step_decode(&mut self, core: &mut dyn Core, metrics: &Metrics) -> TurnStepResult {
        // 1. Check whether the output machine already ended before decoding.
        if self.output.ended() || matches!(self.output.next(), Next::End) {
            return self.emit_finish(Finish::Stop, metrics);
        }

        // 2. Check token budget before invoking Core::decode.
        if self.budget == 0
            || self.output.completion_tokens() >= u64::from(self.budget)
            || self.generated.len() >= self.budget as usize
        {
            return self.emit_finish(Finish::Length, metrics);
        }

        // 3. Ask OutputMachine what the next step is and call Core::decode / Core::decode_walk.
        match self.output.next() {
            Next::End => self.emit_finish(Finish::Stop, metrics),
            Next::Force(id) => {
                let forced = [id];
                let run = match core.decode(self.slot_id, Step::Force(&forced)) {
                    Ok(run) => run,
                    Err(e) => return TurnStepResult::CoreErr(e),
                };
                self.consume_forced_run(run, metrics)
            }
            Next::Free => {
                let pos = self.generated.len() as u64;
                let base_generated = self.generated.len();
                let mut walk = TurnWalk {
                    output: self.output.as_mut(),
                    tx: &self.tx,
                    metrics,
                    cancel: &self.cancel,
                    budget: self.budget,
                    base_generated,
                    extra_generated: Vec::new(),
                    fed_tokens: Vec::new(),
                    ended: None,
                    hit_length: false,
                };
                let step = WalkStep {
                    chooser: self.chooser.as_ref(),
                    prior: &self.generated,
                    pos,
                    draft: self.enable_drafter,
                    walk: &mut walk,
                };
                let outcome = core.decode_walk(self.slot_id, step);
                let TurnWalk {
                    extra_generated,
                    fed_tokens,
                    ended,
                    hit_length,
                    ..
                } = walk;
                self.finish_free_walk(
                    outcome,
                    extra_generated,
                    fed_tokens,
                    ended,
                    hit_length,
                    metrics,
                )
            }
        }
    }

    fn consume_forced_run(&mut self, run: Vec<u32>, metrics: &Metrics) -> TurnStepResult {
        let mut fed_tokens = Vec::with_capacity(run.len());
        for tok in run {
            let before = self.output.completion_tokens();
            let events = self.output.push(tok);
            let after = self.output.completion_tokens();
            let delta = after.saturating_sub(before);
            if delta > 0 {
                metrics.on_tokens_generated(delta);
            }

            let mut observed_end: Option<Finish> = None;
            for ev in events {
                if let Event::End(f) = ev {
                    observed_end = Some(f);
                }
                let _ = self.tx.send(TurnEvent::Output(ev));
            }

            let ended_now = observed_end.is_some()
                || self.output.ended()
                || matches!(self.output.next(), Next::End);

            if ended_now {
                if delta > 0 {
                    self.generated.push(tok);
                    self.forced_tokens = self.forced_tokens.saturating_add(1);
                }
                if let Some(finish) = observed_end {
                    let timings = self.build_timings();
                    return TurnStepResult::Finished {
                        finish,
                        timings,
                        prompt_tokens: self.prompt.len() as u64,
                        completion_tokens: self.output.completion_tokens(),
                    };
                }
                return self.emit_finish(Finish::Stop, metrics);
            }

            self.generated.push(tok);
            fed_tokens.push(tok);
            self.forced_tokens = self.forced_tokens.saturating_add(1);

            if self.output.completion_tokens() >= u64::from(self.budget)
                || self.generated.len() >= self.budget as usize
            {
                return self.emit_finish(Finish::Length, metrics);
            }
        }

        TurnStepResult::Continue { fed_tokens }
    }
}

/// Cached prompt tokens due after `done` of `todo` computed tokens (see
/// [`Turn::take_cached_credit`]): `floor(cached * done / todo)` while prefilling, all of `cached`
/// once `finished` or when there is nothing to compute. Never more than `cached`.
fn cached_credit_due(cached: u64, todo: u64, done: u64, finished: bool) -> u64 {
    if finished || todo == 0 {
        return cached;
    }
    let due = u128::from(cached) * u128::from(done.min(todo)) / u128::from(todo);
    u64::try_from(due).map_or(cached, |d| d.min(cached))
}

/// [`Walk`] driving [`Turn`]'s output machine on every decided token during `Core::decode_walk`.
struct TurnWalk<'a> {
    output: &'a mut dyn OutputMachine,
    tx: &'a UnboundedSender<TurnEvent>,
    metrics: &'a Metrics,
    cancel: &'a AtomicBool,
    budget: u32,
    base_generated: usize,
    extra_generated: Vec<u32>,
    fed_tokens: Vec<u32>,
    ended: Option<Option<Finish>>,
    hit_length: bool,
}

impl Walk for TurnWalk<'_> {
    fn decided(&mut self, tok: u32) -> WalkNext {
        let before = self.output.completion_tokens();
        let events = self.output.push(tok);
        let after = self.output.completion_tokens();
        let delta = after.saturating_sub(before);
        if delta > 0 {
            self.metrics.on_tokens_generated(delta);
        }

        let mut observed_end: Option<Finish> = None;
        for ev in events {
            if let Event::End(f) = ev {
                observed_end = Some(f);
            }
            let _ = self.tx.send(TurnEvent::Output(ev));
        }

        let ended_now = observed_end.is_some()
            || self.output.ended()
            || matches!(self.output.next(), Next::End);

        if ended_now {
            if delta > 0 {
                self.extra_generated.push(tok);
            }
            self.ended = Some(observed_end);
            return WalkNext::Stop;
        }

        self.extra_generated.push(tok);
        self.fed_tokens.push(tok);

        let total_gen = self.base_generated + self.extra_generated.len();
        if self.output.completion_tokens() >= u64::from(self.budget)
            || total_gen >= self.budget as usize
        {
            self.hit_length = true;
            return WalkNext::Stop;
        }

        if !matches!(self.output.next(), Next::Free)
            || self.cancel.load(Ordering::Acquire)
            || self.tx.is_closed()
        {
            return WalkNext::Stop;
        }

        WalkNext::Free
    }

    fn remaining_budget(&self) -> u32 {
        let used = self
            .output
            .completion_tokens()
            .max((self.base_generated + self.extra_generated.len()) as u64);
        u64::from(self.budget)
            .saturating_sub(used)
            .min(u64::from(u32::MAX)) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chat::types::Params;

    struct FakeRow {
        argmax_id: u32,
        logits: Vec<f32>,
    }

    impl Row for FakeRow {
        fn argmax(&self) -> Result<u32, CoreError> {
            Ok(self.argmax_id)
        }

        fn logits(&self) -> Result<&[f32], CoreError> {
            Ok(&self.logits)
        }
    }

    #[test]
    fn sampler_chooser_uses_gpu_argmax_for_plain_greedy_and_logits_otherwise() {
        let row = FakeRow {
            argmax_id: 7,
            logits: vec![0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        };

        let greedy_params = Params {
            temperature: 0.0,
            ..Params::default()
        };
        let greedy = SamplerChooser::new(Sampler::new(greedy_params, 1, 8, vec![]));
        assert_eq!(greedy.choose(0, &[], &row).unwrap(), 7);

        let penalized_params = Params {
            temperature: 0.0,
            presence_penalty: 0.1,
            ..Params::default()
        };
        let host = SamplerChooser::new(Sampler::new(penalized_params, 1, 8, vec![]));
        assert_eq!(host.choose(0, &[], &row).unwrap(), 1);
    }

    /// An output machine that never emits anything (the credit tests only prefill).
    struct Silent;

    impl OutputMachine for Silent {
        fn next(&self) -> Next {
            Next::Free
        }
        fn push(&mut self, _id: u32) -> Vec<Event> {
            Vec::new()
        }
        fn finish(&mut self, _finish: Finish) -> Vec<Event> {
            Vec::new()
        }
        fn completion_tokens(&self) -> u64 {
            0
        }
        fn reasoning_tokens(&self) -> u64 {
            0
        }
    }

    fn turn(prompt_len: usize, cached: usize) -> Turn {
        let job = JobRequest {
            id: "t".into(),
            prompt: vec![7; prompt_len],
            media: Vec::new(),
            budget: 1,
            chooser: Box::new(SamplerChooser::new(Sampler::new(
                Params::default(),
                1,
                8,
                vec![],
            ))),
            output: Box::new(Silent),
            enable_drafter: false,
        };
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let now = Instant::now();
        Turn::new(
            job,
            0,
            cached,
            now,
            now,
            Arc::new(AtomicBool::new(false)),
            tx,
        )
    }

    fn metrics() -> Metrics {
        Metrics::with_footprint_fn(1 << 20, 1, || None)
    }

    /// Run chunks of `chunk` tokens as the engine thread does, crediting after each one; returns
    /// the counter after every chunk.
    fn prefill(t: &mut Turn, m: &Metrics, chunk: usize, max_chunks: usize) -> Vec<u64> {
        let mut seen = Vec::new();
        for _ in 0..max_chunks {
            if !t.is_prefilling() {
                break;
            }
            let (range, last) = t.next_prefill_chunk(chunk);
            t.on_prefill_chunk_done(range.len(), last);
            m.on_prefill_cached(t.take_cached_credit());
            seen.push(m.snapshot().prefill_tokens_cached);
        }
        seen
    }

    #[test]
    fn cached_credit_is_pro_rata_monotonic_and_exact() {
        // 10,000-token prompt, 7,500 reused: 2,500 to compute in chunks of 256.
        let m = metrics();
        let mut t = turn(10_000, 7_500);
        assert!(t.is_prefilling());
        m.on_prefill_cached(t.take_cached_credit());
        assert_eq!(
            m.snapshot().prefill_tokens_cached,
            0,
            "nothing due before a chunk"
        );
        let seen = prefill(&mut t, &m, 256, usize::MAX);
        assert_eq!(seen.len(), 10, "2,500 / 256 rounds up to 10 chunks");
        assert!(seen.windows(2).all(|w| w[0] <= w[1]), "{seen:?}");
        // 7,500 / 2,500 = 3 cached tokens per computed token: 256 computed -> 768 credited.
        assert_eq!(seen[0], 768);
        assert_eq!(*seen.last().unwrap(), 7_500);
        assert_eq!(
            t.take_cached_credit(),
            0,
            "nothing more after the last chunk"
        );

        // A ratio that does not divide evenly still ends at exactly `cached`.
        let m = metrics();
        let mut t = turn(1_000, 333);
        let seen = prefill(&mut t, &m, 7, usize::MAX);
        assert!(seen.windows(2).all(|w| w[0] <= w[1]), "{seen:?}");
        assert_eq!(*seen.last().unwrap(), 333);
    }

    #[test]
    fn a_fully_cached_prompt_credits_all_at_admission() {
        let m = metrics();
        let mut t = turn(4_096, 4_096);
        assert!(!t.is_prefilling());
        m.on_prefill_cached(t.take_cached_credit());
        assert_eq!(m.snapshot().prefill_tokens_cached, 4_096);
        assert_eq!(t.take_cached_credit(), 0);
        // An empty prompt has nothing to credit.
        let mut t = turn(0, 0);
        assert!(!t.is_prefilling());
        assert_eq!(t.take_cached_credit(), 0);
    }

    #[test]
    fn a_cancel_mid_prefill_keeps_its_credit_and_adds_nothing() {
        let m = metrics();
        let mut t = turn(10_000, 7_500);
        let seen = prefill(&mut t, &m, 256, 4);
        assert!(t.is_prefilling());
        // 4 chunks = 1,024 computed -> floor(7,500 * 1,024 / 2,500) = 3,072.
        assert_eq!(*seen.last().unwrap(), 3_072);
        m.on_request_cancelled(t.cancel_phase());
        drop(t);
        let after = m.snapshot();
        assert_eq!(after.prefill_tokens_cached, 3_072);
        assert!(after.prefill_tokens_cached <= 7_500);
    }

    #[test]
    fn no_cache_credits_nothing() {
        let m = metrics();
        let mut t = turn(1_000, 0);
        m.on_prefill_cached(t.take_cached_credit());
        let seen = prefill(&mut t, &m, 256, usize::MAX);
        assert!(!t.is_prefilling());
        assert!(seen.iter().all(|&c| c == 0), "{seen:?}");
    }

    #[test]
    fn credit_due_never_overflows_or_exceeds_cached() {
        assert_eq!(
            cached_credit_due(u64::MAX, u64::MAX, u64::MAX - 1, false),
            u64::MAX - 1
        );
        assert_eq!(cached_credit_due(u64::MAX, 2, 1, false), u64::MAX / 2);
        assert_eq!(cached_credit_due(5, 10, 99, false), 5);
        assert_eq!(cached_credit_due(5, 0, 0, false), 5);
    }
}
