//! Bounded request queue and slot scheduler.
//!
//! Shared between Tokio HTTP handlers and the dedicated engine thread.
//! `Scheduler::submit` awaits a [`SlotGrant`] so queue rejections (`429 queue_full`,
//! `503 queue_timeout`, `503 shutting_down`) happen before any HTTP response
//! headers are sent (§6.1 step 5).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use chat::types::ApiError;
use tokio::sync::{mpsc, oneshot};

use crate::metrics::{CancelPhase, Metrics};
use crate::seam::{Chooser, MediaItem};
use crate::turn::{OutputMachine, TurnEvent};

/// The 500 every request gets once the engine thread has failed.
pub fn engine_failed() -> ApiError {
    ApiError::engine_error("the engine failed; the server is exiting and will be restarted")
}

/// Default maximum waiting requests behind active slots (§10.3).
pub const DEFAULT_QUEUE_DEPTH: usize = 32;

/// Default maximum wait time in the submit queue (§10.3).
pub const DEFAULT_QUEUE_WAIT_SECS: u64 = 600;

/// Default graceful shutdown drain window for running requests (§5.6).
pub const DEFAULT_DRAIN_SECS: u64 = 20;

/// Tuning parameters for the submit queue and shutdown drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedConfig {
    pub queue_depth: usize,
    pub queue_wait: Duration,
    pub drain_timeout: Duration,
}

impl Default for SchedConfig {
    fn default() -> Self {
        Self {
            queue_depth: DEFAULT_QUEUE_DEPTH,
            queue_wait: Duration::from_secs(DEFAULT_QUEUE_WAIT_SECS),
            drain_timeout: Duration::from_secs(DEFAULT_DRAIN_SECS),
        }
    }
}

/// Validated request handed from HTTP (§6.1 steps 1–4) into [`Scheduler::submit`].
pub struct JobRequest {
    pub id: String,
    pub prompt: Vec<u32>,
    /// Decoded images of the request (empty for text-only requests and models without vision).
    pub media: Vec<MediaItem>,
    pub budget: u32,
    pub chooser: Box<dyn Chooser + Send>,
    pub output: Box<dyn OutputMachine>,
    /// Per-request drafter switch (`enable_drafter`, default true; EI §9.5, E6 §9.2).
    pub enable_drafter: bool,
    /// Collect incremental `ReasoningConfidence` into `TurnTimings::reasoning_conf` even when
    /// the caller did not request wire JSON `logprobs` (used by Wave 4 `T5`).
    pub collect_confidence: bool,
}

/// Drop guard that cancels an active or queued request when the caller disconnects (§6.7).
pub struct CancelGuard {
    flag: Arc<AtomicBool>,
    shared: Arc<SchedShared>,
    armed: bool,
}

impl CancelGuard {
    pub(crate) fn new(flag: Arc<AtomicBool>, shared: Arc<SchedShared>) -> Self {
        Self {
            flag,
            shared,
            armed: true,
        }
    }

    /// Prevent drop from marking the request cancelled (call after normal `Done`).
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    /// Immediately signal cancellation and wake the engine thread.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        self.shared.notify_engine();
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
            self.shared.notify_engine();
        }
    }
}

/// Handle returned by [`Scheduler::submit`] only after an execution slot is granted.
///
/// Dropping `SlotGrant` (or its extracted [`CancelGuard`]) before normal completion
/// signals cancellation to the engine thread so the slot is reset and freed (§6.7).
pub struct SlotGrant {
    slot_id: usize,
    events: mpsc::UnboundedReceiver<TurnEvent>,
    cancel_guard: CancelGuard,
}

impl SlotGrant {
    pub(crate) fn new(
        slot_id: usize,
        events: mpsc::UnboundedReceiver<TurnEvent>,
        cancel_flag: Arc<AtomicBool>,
        shared: Arc<SchedShared>,
    ) -> Self {
        Self {
            slot_id,
            events,
            cancel_guard: CancelGuard::new(cancel_flag, shared),
        }
    }

    /// Index of the slot executing this request.
    pub fn slot_id(&self) -> usize {
        self.slot_id
    }

    /// Receive the next [`TurnEvent`] from the engine thread.
    pub async fn recv(&mut self) -> Option<TurnEvent> {
        self.events.recv().await
    }

    /// Borrow the underlying event receiver.
    pub fn events_mut(&mut self) -> &mut mpsc::UnboundedReceiver<TurnEvent> {
        &mut self.events
    }

    /// Disarm cancellation on drop (call after receiving `TurnEvent::Done` / `TurnEvent::Error`).
    pub fn disarm(&mut self) {
        self.cancel_guard.disarm();
    }

    /// Explicitly cancel the running request.
    pub fn cancel(&self) {
        self.cancel_guard.cancel();
    }

    /// Decompose into parts for streaming handlers that move `events` and `CancelGuard`
    /// into an async response body stream.
    pub fn into_parts(self) -> (usize, mpsc::UnboundedReceiver<TurnEvent>, CancelGuard) {
        (self.slot_id, self.events, self.cancel_guard)
    }
}

pub(crate) struct QueuedJob {
    pub(crate) seq: u64,
    pub(crate) job: JobRequest,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) grant_tx: oneshot::Sender<Result<SlotGrant, ApiError>>,
    pub(crate) enqueued_at: Instant,
}

impl QueuedJob {
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || self.grant_tx.is_closed()
    }
}

pub(crate) struct SchedState {
    pub(crate) next_seq: u64,
    pub(crate) free_slots: usize,
    pub(crate) waiting: VecDeque<QueuedJob>,
    pub(crate) stopping: bool,
    pub(crate) force_stop: bool,
    pub(crate) drain_deadline: Option<Instant>,
    /// The engine thread panicked: its message. Nothing is served again.
    pub(crate) failed: Option<String>,
}

/// What the process does when the engine thread fails (registered by the `--serve` process).
type FailureHook = Box<dyn FnOnce(String) + Send>;

pub(crate) struct SchedShared {
    pub(crate) config: SchedConfig,
    pub(crate) metrics: Arc<Metrics>,
    pub(crate) has_drafter: bool,
    pub(crate) state: Mutex<SchedState>,
    pub(crate) condvar: Condvar,
    /// Taken and called once when the engine thread fails; held under its own lock so a hook
    /// registered after the failure is still called.
    failure_hook: Mutex<Option<FailureHook>>,
}

impl SchedShared {
    pub(crate) fn new(
        slots: usize,
        config: SchedConfig,
        metrics: Arc<Metrics>,
        has_drafter: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            metrics,
            has_drafter,
            state: Mutex::new(SchedState {
                next_seq: 1,
                free_slots: slots,
                waiting: VecDeque::new(),
                stopping: false,
                force_stop: false,
                drain_deadline: None,
                failed: None,
            }),
            condvar: Condvar::new(),
            failure_hook: Mutex::new(None),
        })
    }

    pub(crate) fn lock_state(&self) -> MutexGuard<'_, SchedState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn notify_engine(&self) {
        self.condvar.notify_all();
    }

    pub(crate) fn release_slot_count(&self) {
        let mut state = self.lock_state();
        state.free_slots = state.free_slots.saturating_add(1);
    }

    /// Remove cancelled and timed-out entries from the waiting queue while updating metrics.
    pub(crate) fn prune_waiting_locked(&self, state: &mut SchedState, now: Instant) {
        let queue_wait = self.config.queue_wait;
        let mut kept = VecDeque::with_capacity(state.waiting.len());
        while let Some(entry) = state.waiting.pop_front() {
            if entry.is_cancelled() {
                self.metrics.on_request_cancelled(CancelPhase::Waiting);
            } else if now.saturating_duration_since(entry.enqueued_at) >= queue_wait {
                self.metrics.on_dequeue();
                self.metrics.on_request_rejected();
                let _ = entry
                    .grant_tx
                    .send(Err(ApiError::queue_timeout(queue_wait.as_secs())));
            } else {
                kept.push_back(entry);
            }
        }
        state.waiting = kept;
    }

    /// The engine thread failed (S3): no request is served again. Waiting requests get a 500 now,
    /// new ones a 500 at once (in `submit`), and the process's hook is called once.
    pub(crate) fn fail(&self, message: String) {
        let mut hook = self.failure_hook.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut state = self.lock_state();
            if state.failed.is_some() {
                return;
            }
            state.failed = Some(message.clone());
            state.stopping = true;
            state.drain_deadline = Some(Instant::now());
            while let Some(entry) = state.waiting.pop_front() {
                if entry.is_cancelled() {
                    self.metrics.on_request_cancelled(CancelPhase::Waiting);
                } else {
                    self.metrics.on_dequeue();
                    self.metrics.on_request_rejected();
                    let _ = entry.grant_tx.send(Err(engine_failed()));
                }
            }
        }
        self.condvar.notify_all();
        if let Some(h) = hook.take() {
            drop(hook);
            h(message);
        }
    }

    pub(crate) fn failed(&self) -> bool {
        self.lock_state().failed.is_some()
    }

    /// Reject every remaining waiting job with `503 shutting_down`.
    pub(crate) fn reject_all_waiting_shutting_down_locked(&self, state: &mut SchedState) {
        while let Some(entry) = state.waiting.pop_front() {
            if entry.is_cancelled() {
                self.metrics.on_request_cancelled(CancelPhase::Waiting);
            } else {
                self.metrics.on_dequeue();
                self.metrics.on_request_rejected();
                let _ = entry.grant_tx.send(Err(ApiError::shutting_down()));
            }
        }
    }
}

/// Thread-safe handle for submitting requests, inspecting state, and initiating shutdown.
///
/// Metrics accounting note for callers (T10):
/// `Scheduler::submit` increments `metrics.on_request_rejected()` whenever it returns
/// `Err` (`429 queue_full`, `503 queue_timeout`, `503 shutting_down`, or pre-grant
/// `500 engine_error`). HTTP handlers should NOT double-count those rejections.
#[derive(Clone)]
pub struct Scheduler {
    shared: Arc<SchedShared>,
}

impl Scheduler {
    pub(crate) fn from_shared(shared: Arc<SchedShared>) -> Self {
        Self { shared }
    }

    /// Submit a validated request to the FIFO queue and wait until a slot is granted.
    ///
    /// Returns `Err(ApiError)` (and increments `request_rejected_total`) on:
    /// - `503 shutting_down` if shutdown has started,
    /// - `429 queue_full` if the queue is already at capacity,
    /// - `503 queue_timeout` if `config.queue_wait` elapses before a slot becomes free.
    ///
    /// Dropping the returned future while waiting cancels the queued job and increments
    /// `request_cancelled_total` without consuming a slot.
    pub async fn submit(&self, job: JobRequest) -> Result<SlotGrant, ApiError> {
        let cancel = Arc::new(AtomicBool::new(false));
        let (grant_tx, mut grant_rx) = oneshot::channel();
        let now = Instant::now();

        let my_seq = {
            let mut state = self.shared.lock_state();
            if state.failed.is_some() {
                self.shared.metrics.on_request_rejected();
                return Err(engine_failed());
            }
            if state.stopping {
                self.shared.metrics.on_request_rejected();
                return Err(ApiError::shutting_down());
            }

            // Reclaim any cancelled or already-expired queue slots before checking depth.
            self.shared.prune_waiting_locked(&mut state, now);

            let effective_capacity = self
                .shared
                .config
                .queue_depth
                .saturating_add(state.free_slots);
            if state.waiting.len() >= effective_capacity {
                self.shared.metrics.on_request_rejected();
                return Err(ApiError::queue_full(self.shared.config.queue_depth));
            }

            let seq = state.next_seq;
            state.next_seq = state.next_seq.wrapping_add(1);
            state.waiting.push_back(QueuedJob {
                seq,
                job,
                cancel: Arc::clone(&cancel),
                grant_tx,
                enqueued_at: now,
            });
            self.shared.metrics.on_enqueue();
            self.shared.condvar.notify_all();
            seq
        };

        // If this future is dropped while awaiting a slot, mark cancelled and wake engine.
        let mut wait_guard = CancelGuard::new(cancel, Arc::clone(&self.shared));

        match tokio::time::timeout(self.shared.config.queue_wait, &mut grant_rx).await {
            Ok(Ok(res)) => {
                wait_guard.disarm();
                res
            }
            Ok(Err(_closed)) => {
                wait_guard.disarm();
                Err(self.dropped_unanswered())
            }
            Err(_elapsed) => {
                // Attempt to remove our entry directly from the waiting queue so timeout
                // fires promptly even if the engine thread is mid-chunk.
                let removed = {
                    let mut state = self.shared.lock_state();
                    if let Some(pos) = state.waiting.iter().position(|e| e.seq == my_seq) {
                        state.waiting.remove(pos);
                        self.shared.metrics.on_dequeue();
                        self.shared.metrics.on_request_rejected();
                        true
                    } else {
                        false
                    }
                };

                if removed {
                    wait_guard.disarm();
                    return Err(ApiError::queue_timeout(
                        self.shared.config.queue_wait.as_secs(),
                    ));
                }

                // Engine thread already popped our entry right as the timer fired; take its result.
                match grant_rx.await {
                    Ok(res) => {
                        wait_guard.disarm();
                        res
                    }
                    Err(_closed) => {
                        wait_guard.disarm();
                        Err(self.dropped_unanswered())
                    }
                }
            }
        }
    }

    /// Initiate graceful shutdown (§5.6): reject new and waiting requests immediately,
    /// allow running requests up to `config.drain_timeout` to finish, then cut them.
    pub fn begin_shutdown(&self) {
        let mut state = self.shared.lock_state();
        if !state.stopping {
            state.stopping = true;
            state.drain_deadline = Some(Instant::now() + self.shared.config.drain_timeout);
            self.shared
                .reject_all_waiting_shutting_down_locked(&mut state);
            self.shared.condvar.notify_all();
        }
    }

    /// Immediately cut all waiting and running requests (second signal / forced stop, §5.6).
    pub fn force_cancel_all(&self) {
        let mut state = self.shared.lock_state();
        state.stopping = true;
        state.force_stop = true;
        state.drain_deadline = Some(Instant::now());
        self.shared
            .reject_all_waiting_shutting_down_locked(&mut state);
        self.shared.condvar.notify_all();
    }

    /// The engine thread dropped a waiting request without answering it: only a panic does that
    /// (a graceful stop answers every waiting request with `shutting_down`).
    fn dropped_unanswered(&self) -> ApiError {
        let state = self.shared.lock_state();
        if state.stopping && state.failed.is_none() {
            ApiError::shutting_down()
        } else {
            engine_failed()
        }
    }

    /// True once the engine thread has failed (S3): nothing is served again.
    pub fn is_failed(&self) -> bool {
        self.shared.failed()
    }

    /// Call `hook` once with the panic message when the engine thread fails (at once if it
    /// already has). The `--serve` process logs the failure and exits non-zero (S3).
    pub fn on_failure(&self, hook: impl FnOnce(String) + Send + 'static) {
        let mut slot = self
            .shared
            .failure_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let failed = self.shared.lock_state().failed.clone();
        match failed {
            Some(m) => {
                drop(slot);
                hook(m);
            }
            None => *slot = Some(Box::new(hook)),
        }
    }

    /// True once shutdown has begun.
    pub fn is_stopping(&self) -> bool {
        self.shared.lock_state().stopping
    }

    /// Configured queue and drain limits.
    pub fn config(&self) -> SchedConfig {
        self.shared.config
    }

    /// Shared Prometheus metrics store.
    pub fn metrics(&self) -> &Arc<Metrics> {
        &self.shared.metrics
    }

    /// True when the loaded core has a speculative drafter active (EI §9.5, E6 §9.2).
    pub fn has_drafter(&self) -> bool {
        self.shared.has_drafter
    }
}
