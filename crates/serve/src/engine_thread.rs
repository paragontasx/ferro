//! Dedicated single-threaded engine loop driving slots round-robin.
//!
//! Owns the `!Send` `Box<dyn Core>` on an OS thread named `hivengine-engine`.
//! Each tick:
//! 1. Applies cancellations, queue timeouts, shutdown drain deadline, and FIFO slot grants.
//! 2. Advances every busy slot in slot order by one unit (one prefill chunk or one decode step).
//! 3. Sleeps on a condvar whenever all slots are free and the queue is empty.
//!
//! **Panic policy.** The loop runs under `catch_unwind`. If it panics, every
//! running request gets a 500 `engine_error` (an error event on a stream), every waiting and every
//! new request a 500 at once, the scheduler reports failed (`/v1/models` then says `stopping`),
//! and the failure hook the `--serve` process registered logs one line and exits with code 1 so
//! the agent restarts the engine. The core is leaked, not dropped: it may be mid-operation.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chat::types::ApiError;
use tokio::sync::mpsc;

use crate::metrics::{CancelPhase, Metrics};
use crate::sched::{QueuedJob, SchedConfig, SchedShared, Scheduler, SlotGrant};
use crate::seam::{Core, CoreError, CoreInfo, IdleWork, Keep};
use crate::slot::{Slot, SlotState};
use crate::turn::{Turn, TurnEvent, TurnStepResult};

/// Default interval between idle Metal residency keep-alive touches (E5P P10 / S7, `< 0.2 ms`, zero weight reads).
pub const IDLE_TOUCH_INTERVAL: Duration = Duration::from_secs(30);

/// Handle to the running engine thread and its [`Scheduler`].
pub struct EngineHandle {
    scheduler: Scheduler,
    core_info: CoreInfo,
    join_handle: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Spawn the engine thread, constructing the (possibly `!Send`) [`Core`] on that thread.
    pub fn spawn<F>(
        core_factory: F,
        config: SchedConfig,
        metrics: Arc<Metrics>,
    ) -> Result<Self, CoreError>
    where
        F: FnOnce() -> Result<Box<dyn Core>, CoreError> + Send + 'static,
    {
        Self::spawn_with_idle_touch(core_factory, config, metrics, Some(IDLE_TOUCH_INTERVAL))
    }

    /// [`Self::spawn`] with an explicit idle residency keep-alive interval (`None` disables periodic touch).
    pub fn spawn_with_idle_touch<F>(
        core_factory: F,
        config: SchedConfig,
        metrics: Arc<Metrics>,
        idle_touch: Option<Duration>,
    ) -> Result<Self, CoreError>
    where
        F: FnOnce() -> Result<Box<dyn Core>, CoreError> + Send + 'static,
    {
        let (info_tx, info_rx) = std_mpsc::sync_channel::<Result<(CoreInfo, bool), CoreError>>(1);
        let (shared_tx, shared_rx) = std_mpsc::sync_channel::<Arc<SchedShared>>(1);

        let join_handle = thread::Builder::new()
            .name("hivengine-engine".into())
            .spawn(move || {
                let core = match core_factory() {
                    Ok(c) => c,
                    Err(e) => {
                        let _ = info_tx.send(Err(e));
                        return;
                    }
                };
                let info = core.info();
                let has_drafter = core.has_drafter();
                if info_tx.send(Ok((info, has_drafter))).is_err() {
                    return;
                }
                let Ok(shared) = shared_rx.recv() else {
                    return;
                };
                run_guarded(core, &shared, idle_touch);
            })
            .map_err(|e| CoreError::Backend(format!("failed to spawn engine thread: {e}")))?;

        let (core_info, has_drafter) = info_rx
            .recv()
            .map_err(|_| CoreError::Backend("engine thread exited during startup".into()))??;

        let shared = SchedShared::new(core_info.slots, config, metrics, has_drafter);
        let scheduler = Scheduler::from_shared(Arc::clone(&shared));
        shared_tx
            .send(shared)
            .map_err(|_| CoreError::Backend("engine thread exited before entering loop".into()))?;

        Ok(Self {
            scheduler,
            core_info,
            join_handle: Some(join_handle),
        })
    }

    /// Convenience constructor for tests with a `Send` core already constructed.
    pub fn spawn_with_core<C>(core: C, config: SchedConfig, metrics: Arc<Metrics>) -> Self
    where
        C: Core + Send + 'static,
    {
        Self::spawn(move || Ok(Box::new(core) as Box<dyn Core>), config, metrics)
            .expect("spawn_with_core cannot fail in factory")
    }

    /// Convenience constructor for tests with an explicit `idle_touch` interval.
    pub fn spawn_with_core_and_idle_touch<C>(
        core: C,
        config: SchedConfig,
        metrics: Arc<Metrics>,
        idle_touch: Option<Duration>,
    ) -> Self
    where
        C: Core + Send + 'static,
    {
        Self::spawn_with_idle_touch(
            move || Ok(Box::new(core) as Box<dyn Core>),
            config,
            metrics,
            idle_touch,
        )
        .expect("spawn_with_core_and_idle_touch cannot fail in factory")
    }

    /// Cloneable scheduler handle for HTTP routes.
    pub fn scheduler(&self) -> Scheduler {
        self.scheduler.clone()
    }

    /// Static core geometry and serving parameters.
    pub fn core_info(&self) -> &CoreInfo {
        &self.core_info
    }

    /// Trigger graceful shutdown and wait for the engine thread to drain and exit.
    pub fn shutdown_and_join(&mut self) {
        self.scheduler.begin_shutdown();
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }

    /// Call `hook` once with the panic message if the engine thread fails (S3).
    pub fn on_failure(&self, hook: impl FnOnce(String) + Send + 'static) {
        self.scheduler.on_failure(hook);
    }

    /// Trigger immediate forced shutdown (second signal) and wait for the thread to exit.
    pub fn force_shutdown_and_join(&mut self) {
        self.scheduler.force_cancel_all();
        if let Some(jh) = self.join_handle.take() {
            let _ = jh.join();
        }
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}

/// `vllm:kv_cache_usage_perc`'s tokens: the state held by **busy** slots only. An idle slot
/// holding a prefix under `Keep::Prefix` is not live.
fn update_kv_metrics(core: &dyn Core, slots: &[Slot], metrics: &Metrics) {
    let total_held: u64 = slots
        .iter()
        .filter(|s| !s.is_free())
        .map(|s| core.held(s.id()))
        .sum();
    metrics.set_kv_tokens(total_held);
}

/// Maximum total prefill rows executed across all prefilling slots per tick while another slot is
/// actively decoding (`E5P P9` / Tier 2 fairness: bounds inter-token decode stall regardless of
/// how many slots are prefilling concurrently, while amortizing weight and KV reads across
/// 1024-row slices at short context).
pub const SLICE_BUSY: usize = 1024;

/// Minimum interval between opportunistic per-slot disk prefix staging steps while another slot is
/// actively running (bounds CPU memcpy overhead to `< 1%` of peer decode latency while still
/// staging a 128K idle slot to disk in ~3–4s instead of starving indefinitely).
const OPPORTUNISTIC_STAGE_INTERVAL: Duration = Duration::from_millis(200);

/// Depth-aware per-slot prefill slice cap while a peer slot is actively decoding:
/// - `< 32K` held: `1024` rows (~100–250 ms)
/// - `32K..96K` held: `512` rows (~200–350 ms)
/// - `>= 96K` held: `256` rows (~250–450 ms, preventing multi-second decode stalls at 192K+)
pub const fn busy_prefill_slice(held_tokens: u64) -> usize {
    if held_tokens >= 96_000 {
        256
    } else if held_tokens >= 32_000 {
        512
    } else {
        SLICE_BUSY
    }
}

/// End slot `idx` after a request that did not fail (finished, or cancelled while prefilling or
/// decoding): `Keep::Prefix` when the core keeps prefixes and that `end` succeeds, else
/// `Keep::Nothing` (E4 to the byte). At the `ei → main` merge this meets E5's `end_keeping`
/// (`core.info_e5().prefix`).
fn end_ok(core: &mut dyn Core, slots: &mut [Slot], idx: usize) {
    if core.keeps_prefix() && core.end(idx, Keep::Prefix).is_ok() {
        slots[idx].release_keeping_prefix();
    } else {
        let _ = core.end(idx, Keep::Nothing);
        slots[idx].reset();
    }
}

/// The text of a panic's payload.
pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with no message".to_owned()
    }
}

/// The loop under the panic policy (S3).
fn run_guarded(core: Box<dyn Core>, shared: &Arc<SchedShared>, idle_touch: Option<Duration>) {
    let mut core = core;
    let mut slots: Vec<Slot> = (0..core.info().slots).map(Slot::new).collect();
    let run = catch_unwind(AssertUnwindSafe(|| {
        engine_loop(&mut *core, shared, &mut slots, idle_touch)
    }));
    let Err(payload) = run else {
        return;
    };
    let message = panic_message(&*payload);
    for slot in &mut slots {
        if let Some(turn) = slot.take_turn() {
            turn.send_event(TurnEvent::Error(crate::sched::engine_failed()));
            shared.metrics.on_request_failed(turn.fail_phase());
        }
    }
    shared.fail(message);
    // The core may be mid-operation: never run its destructor (the process is exiting).
    std::mem::forget(core);
}

fn finish_decode_turn(
    core: &mut dyn Core,
    shared: &Arc<SchedShared>,
    slots: &mut [Slot],
    idx: usize,
    step_res: TurnStepResult,
) {
    let slot_id = slots[idx].id();
    match step_res {
        TurnStepResult::Continue { fed_tokens } => {
            slots[idx].push_ledger_slice(&fed_tokens);
            update_kv_metrics(&*core, slots, &shared.metrics);
        }
        TurnStepResult::Finished {
            finish,
            timings,
            prompt_tokens,
            completion_tokens,
        } => {
            let turn = slots[idx].take_turn().expect("checked decoding");
            if let Some(line) = core.spec_summary(slot_id) {
                crate::exit::log_line(&line);
            }
            end_ok(core, slots, idx);
            shared
                .metrics
                .on_request_finish(prompt_tokens, completion_tokens);
            shared.release_slot_count();
            update_kv_metrics(&*core, slots, &shared.metrics);
            turn.send_event(TurnEvent::Done { finish, timings });
        }
        TurnStepResult::CoreErr(e) => {
            let turn = slots[idx].take_turn().expect("checked decoding");
            let fail_phase = turn.fail_phase();
            let _ = core.end(slot_id, Keep::Nothing);
            slots[idx].reset();
            shared.metrics.on_request_failed(fail_phase);
            shared.release_slot_count();
            update_kv_metrics(&*core, slots, &shared.metrics);
            turn.send_event(TurnEvent::Error(ApiError::engine_error(e.to_string())));
        }
    }
}

fn engine_loop(
    core: &mut dyn Core,
    shared: &Arc<SchedShared>,
    slots: &mut [Slot],
    idle_touch: Option<Duration>,
) {
    let info = core.info();
    let chunk_size = (info.chunk as usize).max(1);
    let mut last_touch = Instant::now();
    let mut last_opp_stage = Instant::now()
        .checked_sub(OPPORTUNISTIC_STAGE_INTERVAL)
        .unwrap_or_else(Instant::now);
    let mut prefill_cursor: usize = 0;

    loop {
        // Step 1: Queue maintenance, shutdown/drain checks, and FIFO slot grants.
        let mut should_exit = false;
        let mut cut_all_running = false;
        let mut idle = false;
        let mut to_begin: Vec<(usize, QueuedJob)> = Vec::new();

        {
            let mut state = shared.lock_state();
            let now = Instant::now();

            shared.prune_waiting_locked(&mut state, now);

            if state.stopping {
                shared.reject_all_waiting_shutting_down_locked(&mut state);
                if state.force_stop || state.drain_deadline.is_some_and(|dl| now >= dl) {
                    cut_all_running = true;
                }
            } else {
                let mut free: Vec<usize> =
                    slots.iter().filter(|s| s.is_free()).map(Slot::id).collect();
                while !free.is_empty() {
                    while let Some(front) = state.waiting.front() {
                        if front.is_cancelled() {
                            state.waiting.pop_front();
                            shared.metrics.on_request_cancelled(CancelPhase::Waiting);
                        } else {
                            break;
                        }
                    }
                    if let Some(qjob) = state.waiting.pop_front() {
                        let pick = if free.len() == 1 {
                            free[0]
                        } else {
                            core.choose_slot(&free, &qjob.job.prompt, &qjob.job.media)
                        };
                        let pos = free.iter().position(|&f| f == pick).unwrap_or(0);
                        let slot_id = free.remove(pos);
                        state.free_slots = state.free_slots.saturating_sub(1);
                        to_begin.push((slot_id, qjob));
                    } else {
                        break;
                    }
                }
            }

            let any_busy = slots.iter().any(|s| !s.is_free()) || !to_begin.is_empty();
            if !any_busy {
                if state.stopping {
                    should_exit = true;
                } else if state.waiting.is_empty() {
                    idle = true;
                }
            }
        }

        if should_exit {
            break;
        }
        if idle {
            // Stage at most one disk prefix cache file outside the queue mutex while all slots are
            // free; a newly arriving request preempts on the very next pass.
            let work = core.idle_work();
            if work == IdleWork::Did {
                continue;
            }
            let now = Instant::now();
            if let Some(interval) = idle_touch
                && now.saturating_duration_since(last_touch) >= interval
            {
                core.idle_touch();
                last_touch = Instant::now();
                continue;
            }
            let state = shared.lock_state();
            if !state.stopping && state.waiting.is_empty() {
                if work == IdleWork::Blocked {
                    let wait_for = match idle_touch {
                        Some(interval) => Duration::from_millis(5).min(
                            interval.saturating_sub(now.saturating_duration_since(last_touch)),
                        ),
                        None => Duration::from_millis(5),
                    };
                    let _ = shared
                        .condvar
                        .wait_timeout(state, wait_for)
                        .unwrap_or_else(|e| e.into_inner());
                } else if let Some(interval) = idle_touch {
                    let wait_for =
                        interval.saturating_sub(now.saturating_duration_since(last_touch));
                    let _ = shared
                        .condvar
                        .wait_timeout(state, wait_for)
                        .unwrap_or_else(|e| e.into_inner());
                } else {
                    let _guard = shared
                        .condvar
                        .wait(state)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
            continue;
        }
        last_touch = Instant::now();

        // Step 2: If drain deadline expired (or forced stop), cut every running slot.
        if cut_all_running {
            for slot in slots.iter_mut() {
                if let Some(turn) = slot.take_turn() {
                    let fail_phase = turn.fail_phase();
                    let _ = core.end(slot.id(), Keep::Nothing);
                    slot.reset();
                    turn.send_event(TurnEvent::Error(ApiError::shutting_down()));
                    shared.metrics.on_request_failed(fail_phase);
                    shared.release_slot_count();
                }
            }
            update_kv_metrics(&*core, slots, &shared.metrics);
            continue;
        }

        // Step 3: Admit newly granted jobs via Core::begin_with_media (outside the queue mutex).
        for (slot_id, qjob) in to_begin {
            if qjob.is_cancelled() {
                shared.metrics.on_request_cancelled(CancelPhase::Waiting);
                shared.release_slot_count();
                continue;
            }
            match core.begin_with_media(slot_id, &qjob.job.prompt, &qjob.job.media) {
                Ok(cached) => {
                    core.set_draft(slot_id, qjob.job.enable_drafter);
                    let cached = cached.min(qjob.job.prompt.len());
                    let (tx, rx) = mpsc::unbounded_channel();
                    let grant =
                        SlotGrant::new(slot_id, rx, Arc::clone(&qjob.cancel), Arc::clone(shared));
                    shared.metrics.on_dequeue_to_prefill();
                    match qjob.grant_tx.send(Ok(grant)) {
                        Ok(()) => {
                            let started_at = Instant::now();
                            let prefix = qjob.job.prompt[..cached].to_vec();
                            let mut turn = Turn::new(
                                qjob.job,
                                slot_id,
                                cached,
                                qjob.enqueued_at,
                                started_at,
                                qjob.cancel,
                                tx,
                            );
                            if !turn.is_prefilling() {
                                // Empty or 100%-cached prompt needs no prefill chunks.
                                shared.metrics.on_prefill_end(0);
                                shared.metrics.on_prefill_cached(turn.take_cached_credit());
                            }
                            slots[slot_id].assign(turn, &prefix);
                            update_kv_metrics(&*core, slots, &shared.metrics);
                        }
                        Err(returned) => {
                            // Caller dropped submit() right before receiving the grant.
                            if let Ok(mut g) = returned {
                                g.disarm();
                            }
                            let _ = core.end(slot_id, Keep::Nothing);
                            slots[slot_id].reset();
                            shared
                                .metrics
                                .on_request_cancelled(CancelPhase::Prefilling {
                                    computed_tokens: 0,
                                });
                            shared.release_slot_count();
                            update_kv_metrics(&*core, slots, &shared.metrics);
                        }
                    }
                }
                Err(e) => {
                    shared.metrics.on_dequeue();
                    shared.metrics.on_request_rejected();
                    let _ = qjob
                        .grant_tx
                        .send(Err(ApiError::engine_error(e.to_string())));
                    let _ = core.end(slot_id, Keep::Nothing);
                    slots[slot_id].reset();
                    shared.release_slot_count();
                    update_kv_metrics(&*core, slots, &shared.metrics);
                }
            }
        }

        // Step 4: Advance busy slots in slot order, batching pairs of `Next::Free` decoders into a
        // single GPU pass when `core.supports_pair_walk()` and slicing concurrent prefills to
        // `SLICE_BUSY` (Tier 2).
        for idx in 0..slots.len() {
            if !slots[idx].is_free() && slots[idx].turn().is_some_and(Turn::is_cancelled) {
                let turn = slots[idx].take_turn().expect("checked non-free");
                let cancel_phase = turn.cancel_phase();
                end_ok(core, slots, idx);
                shared.metrics.on_request_cancelled(cancel_phase);
                shared.release_slot_count();
                update_kv_metrics(&*core, slots, &shared.metrics);
            }
        }

        let was_decoding: Vec<bool> = slots
            .iter()
            .map(|s| s.phase() == SlotState::Decoding)
            .collect();
        let any_decoding = was_decoding.iter().any(|&d| d);
        let mut prefill_budget = if any_decoding {
            Some(chunk_size.min(SLICE_BUSY))
        } else {
            None
        };
        let can_pair = core.supports_pair_walk();
        let mut paired_done = vec![false; slots.len()];

        // 4a. Advance prefilling slots. When any slot is decoding, enforce a total per-tick
        // prefill row budget of `SLICE_BUSY` across all prefilling slots (round-robin from
        // `prefill_cursor`) so N concurrent prefills never multiply inter-token decode stall by N.
        if !slots.is_empty() {
            let n = slots.len();
            let start = prefill_cursor % n;
            let mut last_prefilled = None;
            for step in 0..n {
                let idx = (start + step) % n;
                if slots[idx].is_free() || slots[idx].phase() != SlotState::Prefilling {
                    continue;
                }
                let slot_id = slots[idx].id();
                let (step_size, depth_weight) = match prefill_budget {
                    Some(0) => break,
                    Some(rem) => {
                        let depth_cap = busy_prefill_slice(core.held(slot_id))
                            .min(chunk_size)
                            .max(1);
                        let weight = (SLICE_BUSY / depth_cap).max(1);
                        let avail_rows = (rem / weight).max(1);
                        (avail_rows.min(depth_cap), weight)
                    }
                    None => (chunk_size, 1),
                };
                let (chunk_range, is_last) = {
                    let turn = slots[idx].turn().expect("checked prefilling");
                    turn.next_prefill_chunk(step_size)
                };
                let prefill_res = {
                    let turn = slots[idx].turn().expect("checked prefilling");
                    core.prefill(slot_id, &turn.prompt()[chunk_range.clone()], is_last)
                };
                match prefill_res {
                    Ok(()) => {
                        let chunk_len = chunk_range.len();
                        if let Some(rem) = prefill_budget.as_mut() {
                            *rem = rem.saturating_sub(chunk_len.saturating_mul(depth_weight));
                        }
                        last_prefilled = Some(idx);
                        let chunk_copy = slots[idx].turn().expect("checked prefilling").prompt()
                            [chunk_range]
                            .to_vec();
                        slots[idx].push_ledger_slice(&chunk_copy);
                        let computed_total = slots[idx]
                            .turn_mut()
                            .expect("checked prefilling")
                            .on_prefill_chunk_done(chunk_len, is_last);
                        shared.metrics.on_prefill_chunk(chunk_len as u64);
                        let cached_credit = slots[idx]
                            .turn_mut()
                            .expect("checked prefilling")
                            .take_cached_credit();
                        shared.metrics.on_prefill_cached(cached_credit);
                        if is_last {
                            shared.metrics.on_prefill_end(computed_total);
                        }
                        update_kv_metrics(&*core, slots, &shared.metrics);
                    }
                    Err(e) => {
                        let turn = slots[idx].take_turn().expect("checked prefilling");
                        let fail_phase = turn.fail_phase();
                        let _ = core.end(slot_id, Keep::Nothing);
                        slots[idx].reset();
                        shared.metrics.on_request_failed(fail_phase);
                        shared.release_slot_count();
                        update_kv_metrics(&*core, slots, &shared.metrics);
                        turn.send_event(TurnEvent::Error(ApiError::engine_error(e.to_string())));
                    }
                }
            }
            if let Some(idx) = last_prefilled {
                prefill_cursor = (idx + 1) % n;
            }
        }

        // 4b. Advance decoding slots that were already in `Decoding` at the start of this tick,
        // batching up to 16 `Next::Free` decoders into one GPU pass when supported.
        for idx in 0..slots.len() {
            if paired_done[idx] || !was_decoding[idx] || slots[idx].is_free() {
                continue;
            }
            if can_pair && slots[idx].turn().is_some_and(Turn::ready_for_free_walk) {
                const MAX_BATCH_SLOTS: usize = 16;
                let mut batch_idxs: Vec<usize> = vec![idx];
                for j in (idx + 1)..slots.len() {
                    if batch_idxs.len() >= MAX_BATCH_SLOTS {
                        break;
                    }
                    if !paired_done[j]
                        && was_decoding[j]
                        && slots[j].phase() == SlotState::Decoding
                        && slots[j].turn().is_some_and(Turn::ready_for_free_walk)
                    {
                        batch_idxs.push(j);
                    }
                }
                if batch_idxs.len() >= 2 {
                    for &j in &batch_idxs {
                        paired_done[j] = true;
                    }
                    let results = {
                        let mut turn_refs: Vec<&mut Turn> = Vec::with_capacity(batch_idxs.len());
                        let mut rem = &mut slots[..];
                        let mut prev_end = 0usize;
                        for &bi in &batch_idxs {
                            let (_, tail) = rem.split_at_mut(bi - prev_end);
                            let (head, rest) = tail.split_at_mut(1);
                            turn_refs.push(head[0].turn_mut().expect("checked decoding"));
                            rem = rest;
                            prev_end = bi + 1;
                        }
                        Turn::step_decode_batch(&mut turn_refs, &mut *core, &shared.metrics)
                    };
                    for (bi, res) in batch_idxs.into_iter().zip(results) {
                        finish_decode_turn(core, shared, slots, bi, res);
                    }
                    continue;
                }
            }
            let step_res = slots[idx]
                .turn_mut()
                .expect("checked decoding")
                .step_decode(&mut *core, &shared.metrics);
            finish_decode_turn(core, shared, slots, idx, step_res);
        }

        // Step 5: Opportunistic per-slot disk prefix staging while at least one slot is free and
        // another is busy (rate-limited to one segment per `OPPORTUNISTIC_STAGE_INTERVAL`).
        if slots.iter().any(Slot::is_free)
            && last_opp_stage.elapsed() >= OPPORTUNISTIC_STAGE_INTERVAL
        {
            let _ = core.idle_work();
            last_opp_stage = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_prefill_slice_scales_down_at_deep_context() {
        assert_eq!(busy_prefill_slice(0), 1024);
        assert_eq!(busy_prefill_slice(31_999), 1024);
        assert_eq!(busy_prefill_slice(32_000), 512);
        assert_eq!(busy_prefill_slice(95_999), 512);
        assert_eq!(busy_prefill_slice(96_000), 256);
        assert_eq!(busy_prefill_slice(220_000), 256);
    }
}
