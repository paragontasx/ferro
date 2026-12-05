//! Consistent Prometheus snapshot and `/metrics` renderer.
//!
//! All counters and gauges live in one small `Copy` struct behind a single [`std::sync::Mutex`]
//! that is held only for nanoseconds during counter updates and snapshot copies. `hivengine:memory_mb`
//! is read at snapshot/render time outside the lock via [`crate::mem::footprint`] (or an injected
//! test hook).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::inkling_prefix_disk::DiskStats;

/// Exact `Content-Type` header required by contract C6 / §6.8.
pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4";

/// Phase of a request at the moment it is cancelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelPhase {
    /// Cancelled while still waiting in the submit queue (never held a slot).
    Waiting,
    /// Cancelled while holding a slot during prefill; `computed_tokens` were added to
    /// `prefill_tokens_live` for this request and are moved atomically to `prefill_tokens_total`.
    Prefilling { computed_tokens: u64 },
    /// Cancelled while holding a slot during decode (prefill already finished and moved to
    /// `prefill_tokens_total`); `prompt_tokens` are credited to `vllm:prompt_tokens_total` (X8).
    Decoding { prompt_tokens: u64 },
}

/// Phase of a running request at the moment it fails (engine error or shutdown drain cut).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailPhase {
    /// Failed while holding a slot during prefill; `computed_tokens` are moved atomically from
    /// `prefill_tokens_live` to `prefill_tokens_total`.
    Prefilling { computed_tokens: u64 },
    /// Failed while holding a slot during decode (prefill already finished); `prompt_tokens` are
    /// credited to `vllm:prompt_tokens_total` (X8).
    Decoding { prompt_tokens: u64 },
}

/// Raw counters and gauges protected by a single mutex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MetricsInner {
    prompt_tokens_total: u64,
    generation_tokens_total: u64,
    request_success_total: u64,
    request_cancelled_total: u64,
    num_requests_running: u64,
    num_requests_waiting: u64,
    kv_tokens_held: u64,
    generation_tokens_live: u64,
    prefill_tokens_total: u64,
    prefill_tokens_live: u64,
    prefill_tokens_cached: u64,
    requests_prefilling: u64,
    request_failed_total: u64,
    request_rejected_total: u64,
    spec_decode_num_drafts_total: u64,
    spec_decode_num_draft_tokens_total: u64,
    spec_decode_num_accepted_tokens_total: u64,
    prefix_disk_enabled: bool,
    prefix_disk_hits_total: u64,
    prefix_disk_misses_total: u64,
    prefix_disk_saved_total: u64,
    prefix_disk_restored_tokens_total: u64,
    prefix_disk_corrupt_total: u64,
    prefix_disk_evicted_total: u64,
}

/// One consistent point-in-time snapshot of all metrics (§6.8, EI §9.5 / E6 §8.5 / HR-NAX F6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetricsSnapshot {
    pub ctx_size: u64,
    pub slots: usize,
    pub prompt_tokens_total: u64,
    pub generation_tokens_total: u64,
    pub request_success_total: u64,
    pub request_cancelled_total: u64,
    pub num_requests_running: u64,
    pub num_requests_waiting: u64,
    pub kv_tokens_held: u64,
    pub kv_cache_usage_perc: f64,
    pub generation_tokens_live: u64,
    pub prefill_tokens_total: u64,
    pub prefill_tokens_live: u64,
    /// Prompt tokens reused from the KV cache, credited pro rata while each prefill runs (and all
    /// at once at admission for a prompt that needs no chunks). Monotonic; `/stats` only, not on
    /// `/metrics`.
    pub prefill_tokens_cached: u64,
    pub requests_prefilling: u64,
    pub request_failed_total: u64,
    pub request_rejected_total: u64,
    pub memory_mb: f64,
    pub spec_decode_num_drafts_total: u64,
    pub spec_decode_num_draft_tokens_total: u64,
    pub spec_decode_num_accepted_tokens_total: u64,
    pub prefix_disk_enabled: bool,
    pub prefix_disk_hits_total: u64,
    pub prefix_disk_misses_total: u64,
    pub prefix_disk_saved_total: u64,
    pub prefix_disk_restored_tokens_total: u64,
    pub prefix_disk_corrupt_total: u64,
    pub prefix_disk_evicted_total: u64,
}

impl MetricsSnapshot {
    /// Slots not currently held (`slots - num_requests_running`).
    pub fn free_slots(&self) -> u64 {
        (self.slots as u64).saturating_sub(self.num_requests_running)
    }

    /// Render all engine metrics in Prometheus text exposition format.
    ///
    /// Matches `fixtures/contract/hivengine_metrics.txt` names, `# HELP`, and `# TYPE` lines,
    /// with no labels.
    pub fn render_prometheus(&self) -> String {
        let mut out = String::with_capacity(2048);

        let _ = writeln!(
            out,
            "# HELP vllm:prompt_tokens_total Prompt tokens of all requests, including tokens restored from a prefix cache."
        );
        let _ = writeln!(out, "# TYPE vllm:prompt_tokens_total counter");
        let _ = writeln!(out, "vllm:prompt_tokens_total {}", self.prompt_tokens_total);

        let _ = writeln!(out, "# HELP vllm:generation_tokens_total Generated tokens.");
        let _ = writeln!(out, "# TYPE vllm:generation_tokens_total counter");
        let _ = writeln!(
            out,
            "vllm:generation_tokens_total {}",
            self.generation_tokens_total
        );

        let _ = writeln!(
            out,
            "# HELP vllm:request_success_total Requests finished normally."
        );
        let _ = writeln!(out, "# TYPE vllm:request_success_total counter");
        let _ = writeln!(
            out,
            "vllm:request_success_total {}",
            self.request_success_total
        );

        let _ = writeln!(
            out,
            "# HELP vllm:request_cancelled_total Requests cancelled by the client going away."
        );
        let _ = writeln!(out, "# TYPE vllm:request_cancelled_total counter");
        let _ = writeln!(
            out,
            "vllm:request_cancelled_total {}",
            self.request_cancelled_total
        );

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_running Requests in a slot now."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_running gauge");
        let _ = writeln!(
            out,
            "vllm:num_requests_running {}",
            self.num_requests_running
        );

        let _ = writeln!(
            out,
            "# HELP vllm:num_requests_waiting Requests waiting for a slot."
        );
        let _ = writeln!(out, "# TYPE vllm:num_requests_waiting gauge");
        let _ = writeln!(
            out,
            "vllm:num_requests_waiting {}",
            self.num_requests_waiting
        );

        let _ = writeln!(
            out,
            "# HELP vllm:kv_cache_usage_perc Fraction of live KV slots in use (0..1)."
        );
        let _ = writeln!(out, "# TYPE vllm:kv_cache_usage_perc gauge");
        let _ = writeln!(out, "vllm:kv_cache_usage_perc {}", self.kv_cache_usage_perc);

        let _ = writeln!(
            out,
            "# HELP hivengine:generation_tokens_live Finished generated tokens plus tokens generated so far by running requests."
        );
        let _ = writeln!(out, "# TYPE hivengine:generation_tokens_live counter");
        let _ = writeln!(
            out,
            "hivengine:generation_tokens_live {}",
            self.generation_tokens_live
        );

        let _ = writeln!(
            out,
            "# HELP hivengine:prefill_tokens_total Prompt tokens computed in finished prefills."
        );
        let _ = writeln!(out, "# TYPE hivengine:prefill_tokens_total counter");
        let _ = writeln!(
            out,
            "hivengine:prefill_tokens_total {}",
            self.prefill_tokens_total
        );

        let _ = writeln!(
            out,
            "# HELP hivengine:prefill_tokens_live Prompt tokens computed so far by prefills still running."
        );
        let _ = writeln!(out, "# TYPE hivengine:prefill_tokens_live gauge");
        let _ = writeln!(
            out,
            "hivengine:prefill_tokens_live {}",
            self.prefill_tokens_live
        );

        let _ = writeln!(
            out,
            "# HELP hivengine:requests_prefilling Requests in prefill now."
        );
        let _ = writeln!(out, "# TYPE hivengine:requests_prefilling gauge");
        let _ = writeln!(
            out,
            "hivengine:requests_prefilling {}",
            self.requests_prefilling
        );

        let _ = writeln!(
            out,
            "# HELP hivengine:request_failed_total Requests that ended in an engine error."
        );
        let _ = writeln!(out, "# TYPE hivengine:request_failed_total counter");
        let _ = writeln!(
            out,
            "hivengine:request_failed_total {}",
            self.request_failed_total
        );

        let _ = writeln!(
            out,
            "# HELP hivengine:request_rejected_total Requests refused (bad body, too long, queue full)."
        );
        let _ = writeln!(out, "# TYPE hivengine:request_rejected_total counter");
        let _ = writeln!(
            out,
            "hivengine:request_rejected_total {}",
            self.request_rejected_total
        );

        let _ = writeln!(
            out,
            "# HELP hivengine:memory_mb Resident memory reported by the engine in MiB."
        );
        let _ = writeln!(out, "# TYPE hivengine:memory_mb gauge");
        let _ = writeln!(out, "hivengine:memory_mb {:.2}", self.memory_mb);

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_drafts_total Speculative decoding draft rounds."
        );
        let _ = writeln!(out, "# TYPE vllm:spec_decode_num_drafts_total counter");
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_drafts_total {}",
            self.spec_decode_num_drafts_total
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_draft_tokens_total Speculative decoding tokens drafted."
        );
        let _ = writeln!(
            out,
            "# TYPE vllm:spec_decode_num_draft_tokens_total counter"
        );
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_draft_tokens_total {}",
            self.spec_decode_num_draft_tokens_total
        );

        let _ = writeln!(
            out,
            "# HELP vllm:spec_decode_num_accepted_tokens_total Speculative decoding drafted tokens accepted."
        );
        let _ = writeln!(
            out,
            "# TYPE vllm:spec_decode_num_accepted_tokens_total counter"
        );
        let _ = writeln!(
            out,
            "vllm:spec_decode_num_accepted_tokens_total {}",
            self.spec_decode_num_accepted_tokens_total
        );

        if self.prefix_disk_enabled {
            let _ = writeln!(
                out,
                "# HELP hivengine:prefix_disk_hits_total Disk prefix cache restore hits."
            );
            let _ = writeln!(out, "# TYPE hivengine:prefix_disk_hits_total counter");
            let _ = writeln!(
                out,
                "hivengine:prefix_disk_hits_total {}",
                self.prefix_disk_hits_total
            );

            let _ = writeln!(
                out,
                "# HELP hivengine:prefix_disk_misses_total Disk prefix cache lookups that missed."
            );
            let _ = writeln!(out, "# TYPE hivengine:prefix_disk_misses_total counter");
            let _ = writeln!(
                out,
                "hivengine:prefix_disk_misses_total {}",
                self.prefix_disk_misses_total
            );

            let _ = writeln!(
                out,
                "# HELP hivengine:prefix_disk_saved_total Prefix checkpoints persisted to disk."
            );
            let _ = writeln!(out, "# TYPE hivengine:prefix_disk_saved_total counter");
            let _ = writeln!(
                out,
                "hivengine:prefix_disk_saved_total {}",
                self.prefix_disk_saved_total
            );

            let _ = writeln!(
                out,
                "# HELP hivengine:prefix_disk_restored_tokens_total Prompt tokens restored from the disk prefix cache."
            );
            let _ = writeln!(
                out,
                "# TYPE hivengine:prefix_disk_restored_tokens_total counter"
            );
            let _ = writeln!(
                out,
                "hivengine:prefix_disk_restored_tokens_total {}",
                self.prefix_disk_restored_tokens_total
            );

            let _ = writeln!(
                out,
                "# HELP hivengine:prefix_disk_corrupt_total Corrupt disk prefix cache entries deleted."
            );
            let _ = writeln!(out, "# TYPE hivengine:prefix_disk_corrupt_total counter");
            let _ = writeln!(
                out,
                "hivengine:prefix_disk_corrupt_total {}",
                self.prefix_disk_corrupt_total
            );

            let _ = writeln!(
                out,
                "# HELP hivengine:prefix_disk_evicted_total Disk prefix cache entries evicted by budget or limit."
            );
            let _ = writeln!(out, "# TYPE hivengine:prefix_disk_evicted_total counter");
            let _ = writeln!(
                out,
                "hivengine:prefix_disk_evicted_total {}",
                self.prefix_disk_evicted_total
            );
        }

        out
    }
}

type FootprintFn = Box<dyn Fn() -> Option<u64> + Send + Sync>;
type DiskReader = Arc<dyn Fn() -> DiskStats + Send + Sync>;

/// Shared thread-safe metrics store for `hivengine --serve`.
pub struct Metrics {
    ctx_size: AtomicU64,
    slots: AtomicUsize,
    inner: Mutex<MetricsInner>,
    footprint_fn: FootprintFn,
    prefix_disk_reader: Mutex<Option<DiskReader>>,
}

impl std::fmt::Debug for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Metrics")
            .field("ctx_size", &self.ctx_size())
            .field("slots", &self.slots())
            .field("inner", &self.lock_inner())
            .finish()
    }
}

impl Metrics {
    /// Create a new metrics store backed by the real process footprint reading
    /// ([`crate::mem::footprint`]).
    pub fn new(ctx_size: u64, slots: usize) -> Self {
        Self::with_footprint_fn(ctx_size, slots, crate::mem::footprint)
    }

    /// Create a metrics store with an injectable footprint reader (for deterministic tests).
    pub fn with_footprint_fn<F>(ctx_size: u64, slots: usize, footprint_fn: F) -> Self
    where
        F: Fn() -> Option<u64> + Send + Sync + 'static,
    {
        Self {
            ctx_size: AtomicU64::new(ctx_size),
            slots: AtomicUsize::new(slots),
            inner: Mutex::new(MetricsInner::default()),
            footprint_fn: Box::new(footprint_fn),
            prefix_disk_reader: Mutex::new(None),
        }
    }

    /// Configured context size per slot (`--ctx-size`).
    pub fn ctx_size(&self) -> u64 {
        self.ctx_size.load(Ordering::Acquire)
    }

    /// Configured concurrent slot count (`--max-concurrent`).
    pub fn slots(&self) -> usize {
        self.slots.load(Ordering::Acquire)
    }

    /// Update slot / context geometry when hot-reloading a model in-process.
    pub fn reconfigure(&self, ctx_size: u64, slots: usize) {
        self.ctx_size.store(ctx_size, Ordering::Release);
        self.slots.store(slots, Ordering::Release);
        let mut g = self.lock_inner();
        g.num_requests_running = 0;
        g.num_requests_waiting = 0;
        g.requests_prefilling = 0;
        g.kv_tokens_held = 0;
    }

    /// Total KV token capacity (`ctx_size * slots`).
    pub fn kv_capacity(&self) -> u64 {
        self.ctx_size().saturating_mul(self.slots() as u64)
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, MetricsInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A validated request entered the submit queue.
    pub fn on_enqueue(&self) {
        let mut g = self.lock_inner();
        g.num_requests_waiting = g.num_requests_waiting.saturating_add(1);
    }

    /// A request left the submit queue (without starting a slot yet).
    pub fn on_dequeue(&self) {
        let mut g = self.lock_inner();
        g.num_requests_waiting = g.num_requests_waiting.saturating_sub(1);
    }

    /// A slot was granted and entered prefill.
    pub fn on_prefill_start(&self) {
        let max_slots = self.slots() as u64;
        let mut g = self.lock_inner();
        g.num_requests_running = g.num_requests_running.saturating_add(1).min(max_slots);
        g.requests_prefilling = g.requests_prefilling.saturating_add(1).min(max_slots);
    }

    /// Atomically dequeue a waiting request and start its prefill in a slot under one lock.
    pub fn on_dequeue_to_prefill(&self) {
        let max_slots = self.slots() as u64;
        let mut g = self.lock_inner();
        g.num_requests_waiting = g.num_requests_waiting.saturating_sub(1);
        g.num_requests_running = g.num_requests_running.saturating_add(1).min(max_slots);
        g.requests_prefilling = g.requests_prefilling.saturating_add(1).min(max_slots);
    }

    /// A prefill chunk of `tokens` rows completed for an active prefill.
    pub fn on_prefill_chunk(&self, tokens: u64) {
        let mut g = self.lock_inner();
        g.prefill_tokens_live = g.prefill_tokens_live.saturating_add(tokens);
    }

    /// `tokens` cached prompt tokens were credited to a prefill
    /// ([`crate::turn::Turn::take_cached_credit`]). The counter only grows: a request that ends
    /// early keeps what it was credited.
    pub fn on_prefill_cached(&self, tokens: u64) {
        if tokens == 0 {
            return;
        }
        let mut g = self.lock_inner();
        g.prefill_tokens_cached = g.prefill_tokens_cached.saturating_add(tokens);
    }

    /// An active prefill ended; moves `computed_tokens` from `prefill_tokens_live` to
    /// `prefill_tokens_total` under one lock so `_live + _total` never decreases (§6.8).
    pub fn on_prefill_end(&self, computed_tokens: u64) {
        let mut g = self.lock_inner();
        g.requests_prefilling = g.requests_prefilling.saturating_sub(1);
        g.prefill_tokens_live = g.prefill_tokens_live.saturating_sub(computed_tokens);
        g.prefill_tokens_total = g.prefill_tokens_total.saturating_add(computed_tokens);
    }

    /// One generated token was produced by a running request (monotonic live counter, X7).
    pub fn on_token_generated(&self) {
        self.on_tokens_generated(1);
    }

    /// `count` generated tokens were produced by a running request (monotonic live counter, X7).
    pub fn on_tokens_generated(&self, count: u64) {
        let mut g = self.lock_inner();
        g.generation_tokens_live = g.generation_tokens_live.saturating_add(count);
    }

    /// A running request finished normally (`stop`, `length`, or `tool_calls`) after its prefill
    /// had already completed.
    pub fn on_request_finish(&self, prompt_tokens: u64, completion_tokens: u64) {
        let mut g = self.lock_inner();
        g.num_requests_running = g.num_requests_running.saturating_sub(1);
        g.request_success_total = g.request_success_total.saturating_add(1);
        g.prompt_tokens_total = g.prompt_tokens_total.saturating_add(prompt_tokens);
        g.generation_tokens_total = g.generation_tokens_total.saturating_add(completion_tokens);
    }

    /// A request ended because the client disconnected (waiting, prefilling, or decoding).
    pub fn on_request_cancelled(&self, phase: CancelPhase) {
        let mut g = self.lock_inner();
        g.request_cancelled_total = g.request_cancelled_total.saturating_add(1);
        match phase {
            CancelPhase::Waiting => {
                g.num_requests_waiting = g.num_requests_waiting.saturating_sub(1);
            }
            CancelPhase::Prefilling { computed_tokens } => {
                g.num_requests_running = g.num_requests_running.saturating_sub(1);
                g.requests_prefilling = g.requests_prefilling.saturating_sub(1);
                g.prefill_tokens_live = g.prefill_tokens_live.saturating_sub(computed_tokens);
                g.prefill_tokens_total = g.prefill_tokens_total.saturating_add(computed_tokens);
            }
            CancelPhase::Decoding { prompt_tokens } => {
                g.num_requests_running = g.num_requests_running.saturating_sub(1);
                g.prompt_tokens_total = g.prompt_tokens_total.saturating_add(prompt_tokens);
            }
        }
    }

    /// A running request ended in an engine error or was cut by shutdown after drain (§6.8).
    pub fn on_request_failed(&self, phase: FailPhase) {
        let mut g = self.lock_inner();
        g.request_failed_total = g.request_failed_total.saturating_add(1);
        match phase {
            FailPhase::Prefilling { computed_tokens } => {
                g.num_requests_running = g.num_requests_running.saturating_sub(1);
                g.requests_prefilling = g.requests_prefilling.saturating_sub(1);
                g.prefill_tokens_live = g.prefill_tokens_live.saturating_sub(computed_tokens);
                g.prefill_tokens_total = g.prefill_tokens_total.saturating_add(computed_tokens);
            }
            FailPhase::Decoding { prompt_tokens } => {
                g.num_requests_running = g.num_requests_running.saturating_sub(1);
                g.prompt_tokens_total = g.prompt_tokens_total.saturating_add(prompt_tokens);
            }
        }
    }

    /// A completion request was rejected (400, 404 `model_not_found`, 413, 429, or 503; not 401).
    pub fn on_request_rejected(&self) {
        let mut g = self.lock_inner();
        g.request_rejected_total = g.request_rejected_total.saturating_add(1);
    }

    /// Update the total KV tokens currently held across all slots (`Σ core.held(slot)`).
    pub fn set_kv_tokens(&self, held_tokens: u64) {
        let mut g = self.lock_inner();
        g.kv_tokens_held = held_tokens;
    }

    /// Record speculative decoding round counts live per round.
    ///
    /// Moves `vllm:spec_decode_num_drafts_total` by `rounds` (1 per round that verified at least
    /// one guess), `..._draft_tokens_total` by `drafted`, and `..._accepted_tokens_total` by
    /// `accepted`.
    pub fn on_spec_round(&self, rounds: u64, drafted: u64, accepted: u64) {
        if rounds == 0 && drafted == 0 && accepted == 0 {
            return;
        }
        let mut g = self.lock_inner();
        g.spec_decode_num_drafts_total = g.spec_decode_num_drafts_total.saturating_add(rounds);
        g.spec_decode_num_draft_tokens_total =
            g.spec_decode_num_draft_tokens_total.saturating_add(drafted);
        g.spec_decode_num_accepted_tokens_total = g
            .spec_decode_num_accepted_tokens_total
            .saturating_add(accepted);
    }

    /// Enable or disable rendering of `hivengine:prefix_disk_*` counters on `/metrics`.
    pub fn set_prefix_disk_enabled(&self, enabled: bool) {
        self.lock_inner().prefix_disk_enabled = enabled;
    }

    /// Attach a live reader for an open [`crate::inkling_prefix_disk::InklingDiskTier`], enabling
    /// the 6 `hivengine:prefix_disk_*` Prometheus counters on `/metrics`.
    pub fn attach_prefix_disk(&self, reader: DiskReader) {
        *self
            .prefix_disk_reader
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(reader);
        self.lock_inner().prefix_disk_enabled = true;
    }

    /// Detach any attached disk prefix cache reader when unloading a model.
    pub fn clear_prefix_disk(&self) {
        *self
            .prefix_disk_reader
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        self.lock_inner().prefix_disk_enabled = false;
    }

    /// Record a disk prefix cache restore hit directly (unit tests without an attached tier).
    pub fn on_prefix_disk_hit(&self, restored_tokens: u64) {
        let mut g = self.lock_inner();
        g.prefix_disk_hits_total = g.prefix_disk_hits_total.saturating_add(1);
        g.prefix_disk_restored_tokens_total = g
            .prefix_disk_restored_tokens_total
            .saturating_add(restored_tokens);
    }

    /// Record a disk prefix cache lookup miss directly.
    pub fn on_prefix_disk_miss(&self) {
        let mut g = self.lock_inner();
        g.prefix_disk_misses_total = g.prefix_disk_misses_total.saturating_add(1);
    }

    /// Record saved disk prefix checkpoints directly.
    pub fn on_prefix_disk_saved(&self, count: u64) {
        let mut g = self.lock_inner();
        g.prefix_disk_saved_total = g.prefix_disk_saved_total.saturating_add(count);
    }

    /// Record a corrupt disk prefix cache entry deletion directly.
    pub fn on_prefix_disk_corrupt(&self) {
        let mut g = self.lock_inner();
        g.prefix_disk_corrupt_total = g.prefix_disk_corrupt_total.saturating_add(1);
    }

    /// Record a disk prefix cache eviction directly.
    pub fn on_prefix_disk_evicted(&self) {
        let mut g = self.lock_inner();
        g.prefix_disk_evicted_total = g.prefix_disk_evicted_total.saturating_add(1);
    }

    /// Copy one consistent snapshot of all counters/gauges under the mutex, then read process
    /// memory outside the lock.
    pub fn snapshot(&self) -> MetricsSnapshot {
        let raw = *self.lock_inner();
        let disk_live = self
            .prefix_disk_reader
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|r| r())
            .unwrap_or_default();
        let cap = self.kv_capacity();
        let kv_cache_usage_perc = if cap == 0 {
            0.0
        } else {
            (raw.kv_tokens_held as f64 / cap as f64).clamp(0.0, 1.0)
        };
        let memory_mb = (self.footprint_fn)()
            .map(|bytes| bytes as f64 / (1u64 << 20) as f64)
            .unwrap_or(0.0);

        MetricsSnapshot {
            ctx_size: self.ctx_size(),
            slots: self.slots(),
            prompt_tokens_total: raw.prompt_tokens_total,
            generation_tokens_total: raw.generation_tokens_total,
            request_success_total: raw.request_success_total,
            request_cancelled_total: raw.request_cancelled_total,
            num_requests_running: raw.num_requests_running,
            num_requests_waiting: raw.num_requests_waiting,
            kv_tokens_held: raw.kv_tokens_held,
            kv_cache_usage_perc,
            generation_tokens_live: raw.generation_tokens_live,
            prefill_tokens_total: raw.prefill_tokens_total,
            prefill_tokens_live: raw.prefill_tokens_live,
            prefill_tokens_cached: raw.prefill_tokens_cached,
            requests_prefilling: raw.requests_prefilling,
            request_failed_total: raw.request_failed_total,
            request_rejected_total: raw.request_rejected_total,
            memory_mb,
            spec_decode_num_drafts_total: raw.spec_decode_num_drafts_total,
            spec_decode_num_draft_tokens_total: raw.spec_decode_num_draft_tokens_total,
            spec_decode_num_accepted_tokens_total: raw.spec_decode_num_accepted_tokens_total,
            prefix_disk_enabled: raw.prefix_disk_enabled,
            prefix_disk_hits_total: raw.prefix_disk_hits_total.saturating_add(disk_live.hits),
            prefix_disk_misses_total: raw
                .prefix_disk_misses_total
                .saturating_add(disk_live.misses),
            prefix_disk_saved_total: raw.prefix_disk_saved_total.saturating_add(disk_live.saved),
            prefix_disk_restored_tokens_total: raw
                .prefix_disk_restored_tokens_total
                .saturating_add(disk_live.restored_tokens),
            prefix_disk_corrupt_total: raw
                .prefix_disk_corrupt_total
                .saturating_add(disk_live.corrupt),
            prefix_disk_evicted_total: raw
                .prefix_disk_evicted_total
                .saturating_add(disk_live.evicted),
        }
    }

    /// Snapshot and render the `/metrics` Prometheus page (C6, §6.8).
    pub fn render_prometheus(&self) -> String {
        self.snapshot().render_prometheus()
    }
}
