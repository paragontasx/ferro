//! `GET /stats`: one JSON page of live numbers for the dashboard (`docs/dashboard.md`).
//!
//! Three stores feed it, each a short ring behind a `std` mutex held only to push or copy:
//! - [`History`]: one [`Sample`] a second ([`sample`], driven by [`run_sampler`]), the last 15 min.
//! - [`Recent`]: one [`RecentRow`] per finished or failed request, pushed by
//!   [`super::RequestLog`], the last 64.
//! - [`RunInfo`]: the run's flags, set once at start.
//! - [`BootInfo`]: what the load resolved (dtypes, drafter, memory bill), set once at ready.
//!
//! History columns are only ever appended (`prefill_tokens_cached` came last), so a column's index
//! never moves; the page looks new columns up by name in `history.columns`.
//!
//! [`Recent`] also keeps two lifetime sums over finished requests (`prompt_n`, `cached_n`) for
//! the `cache` block: the token-weighted KV cache hit rate since start.
//!
//! Privacy rule: nothing here ever holds prompt text, output text, image bytes or the key. A row
//! is numbers, the request id, the route, the finish word and the error code.
//!
//! Sampling reads [`crate::metrics::Metrics::snapshot`] only: it never waits on the engine thread.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use chat::types::{ApiError, Finish};
use serde_json::{Value, json};

use super::AppState;
use crate::cli::ServeArgs;
use crate::metrics::MetricsSnapshot;
use crate::turn::TurnTimings;

/// Version of the `/stats` shape; bumped on any breaking change.
pub const SCHEMA: u32 = 1;
/// Milliseconds between two history samples.
pub const HISTORY_INTERVAL_MS: u64 = 1000;
/// History samples kept: 15 minutes at one a second.
pub const HISTORY_CAP: usize = 900;
/// Finished or failed requests kept.
pub const RECENT_CAP: usize = 64;
/// What each history sample array holds, in order.
///
/// New columns are only ever appended, so an index never moves (`schema` stays 1).
pub const HISTORY_COLUMNS: [&str; 8] = [
    "t_unix_ms",
    "generation_tokens_live",
    "prefill_tokens_computed",
    "running",
    "waiting",
    "kv_tokens_held",
    "footprint_bytes",
    "prefill_tokens_cached",
];

/// Milliseconds since the Unix epoch (0 if the clock is before it).
pub fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// A fixed-size ring: pushing onto a full ring drops the oldest item.
struct Ring<T> {
    cap: usize,
    items: Mutex<VecDeque<T>>,
}

impl<T: Clone> Ring<T> {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            items: Mutex::new(VecDeque::with_capacity(cap)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<T>> {
        self.items.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn push(&self, v: T) {
        let mut g = self.lock();
        while g.len() >= self.cap {
            g.pop_front();
        }
        g.push_back(v);
    }

    fn len(&self) -> usize {
        self.lock().len()
    }

    /// Oldest first.
    fn copy(&self) -> Vec<T> {
        self.lock().iter().cloned().collect()
    }
}

/// One history point.
///
/// The three token columns are monotonic counters that move while requests run, so the rate
/// between two samples is the work done in that second: `generation_tokens_live` (finished plus
/// running generated tokens), `prefill_tokens_computed` (`prefill_tokens_total +
/// prefill_tokens_live`) and `prefill_tokens_cached` (prompt tokens reused from the KV cache,
/// credited pro rata as each prefill runs). The `_total` counters alone move only when a request
/// ends, which would read as zero during a long decode and as a spike at its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub t_unix_ms: u64,
    pub generation_tokens_live: u64,
    pub prefill_tokens_computed: u64,
    pub running: u64,
    pub waiting: u64,
    pub kv_tokens_held: u64,
    pub footprint_bytes: Option<u64>,
    pub prefill_tokens_cached: u64,
}

impl Sample {
    pub fn from_snapshot(s: &MetricsSnapshot, t_unix_ms: u64) -> Self {
        Self {
            t_unix_ms,
            generation_tokens_live: s.generation_tokens_live,
            prefill_tokens_computed: s.prefill_tokens_total.saturating_add(s.prefill_tokens_live),
            running: s.num_requests_running,
            waiting: s.num_requests_waiting,
            kv_tokens_held: s.kv_tokens_held,
            footprint_bytes: footprint_bytes(s),
            prefill_tokens_cached: s.prefill_tokens_cached,
        }
    }

    fn to_json(self) -> Value {
        json!([
            self.t_unix_ms,
            self.generation_tokens_live,
            self.prefill_tokens_computed,
            self.running,
            self.waiting,
            self.kv_tokens_held,
            self.footprint_bytes,
            self.prefill_tokens_cached,
        ])
    }
}

/// The footprint behind `memory_mb` in bytes; `None` when it could not be read (`memory_mb` 0).
fn footprint_bytes(s: &MetricsSnapshot) -> Option<u64> {
    // `memory_mb` is bytes / 2^20 in an f64: exact for any real footprint, so this round-trips.
    (s.memory_mb > 0.0).then(|| (s.memory_mb * f64::from(1u32 << 20)).round() as u64)
}

/// The last [`HISTORY_CAP`] samples.
pub struct History(Ring<Sample>);

impl Default for History {
    fn default() -> Self {
        Self(Ring::new(HISTORY_CAP))
    }
}

impl History {
    pub fn push(&self, s: Sample) {
        self.0.push(s);
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Oldest first.
    pub fn samples(&self) -> Vec<Sample> {
        self.0.copy()
    }
}

/// How a request ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outcome {
    Done {
        finish: &'static str,
        timings: TurnTimings,
    },
    Failed {
        code: &'static str,
    },
}

/// One finished or failed request: numbers and labels only (see the module's privacy rule).
#[derive(Clone, Debug, PartialEq)]
pub struct RecentRow {
    pub t_unix_ms: u64,
    pub id: String,
    pub route: &'static str,
    pub stream: bool,
    pub effort: Option<String>,
    pub outcome: Outcome,
}

impl RecentRow {
    pub fn done(log: &super::RequestLog, finish: Finish, timings: &TurnTimings) -> Self {
        Self::new(
            log,
            Outcome::Done {
                finish: finish.as_str(),
                timings: *timings,
            },
        )
    }

    pub fn failed(log: &super::RequestLog, err: &ApiError) -> Self {
        Self::new(log, Outcome::Failed { code: err.code })
    }

    fn new(log: &super::RequestLog, outcome: Outcome) -> Self {
        Self {
            t_unix_ms: unix_ms(),
            id: log.id.clone(),
            route: log.route,
            stream: log.stream,
            effort: log.effort.clone(),
            outcome,
        }
    }

    fn to_json(&self) -> Value {
        let mut v = json!({
            "t_unix_ms": self.t_unix_ms,
            "id": self.id,
            "route": self.route,
            "stream": self.stream,
            "effort": self.effort,
            "slot": null, "prompt_n": null, "cached_n": null, "gen_n": null, "reasoning_n": null,
            "forced_n": null, "draft_n": null, "draft_accepted_n": null, "wait_ms": null,
            "prefill_ms": null, "decode_ms": null, "finish": null, "error": null,
        });
        match self.outcome {
            Outcome::Done { finish, timings: t } => {
                v["slot"] = json!(t.slot_id);
                v["prompt_n"] = json!(t.prompt_n);
                v["cached_n"] = json!(t.cached_n);
                v["gen_n"] = json!(t.predicted_n);
                v["reasoning_n"] = json!(t.reasoning_tokens);
                v["forced_n"] = json!(t.forced_tokens);
                v["draft_n"] = json!(t.draft_n);
                v["draft_accepted_n"] = json!(t.draft_accepted_n);
                v["wait_ms"] = json!(t.wait_ms);
                v["prefill_ms"] = json!(t.prompt_ms);
                v["decode_ms"] = json!(t.predicted_ms);
                v["finish"] = json!(finish);
            }
            Outcome::Failed { code } => v["error"] = json!(code),
        }
        v
    }
}

/// The last [`RECENT_CAP`] finished or failed requests, plus lifetime prompt / cached token sums
/// over every finished one (the ring forgets, the sums do not).
pub struct Recent {
    ring: Ring<RecentRow>,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
}

impl Default for Recent {
    fn default() -> Self {
        Self {
            ring: Ring::new(RECENT_CAP),
            prompt_tokens: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
        }
    }
}

/// Lifetime sums of `prompt_n` and `cached_n` over finished requests (`/stats` `cache`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheSums {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
}

impl Recent {
    pub fn push(&self, row: RecentRow) {
        if let Outcome::Done { timings: t, .. } = &row.outcome {
            self.prompt_tokens.fetch_add(t.prompt_n, Ordering::Relaxed);
            self.cached_tokens.fetch_add(t.cached_n, Ordering::Relaxed);
        }
        self.ring.push(row);
    }

    pub fn len(&self) -> usize {
        self.ring.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Newest first.
    pub fn rows(&self) -> Vec<RecentRow> {
        let mut v = self.ring.copy();
        v.reverse();
        v
    }

    /// The lifetime sums (two relaxed loads: a request finishing in between may show in one only).
    pub fn cache_sums(&self) -> CacheSums {
        CacheSums {
            prompt_tokens: self.prompt_tokens.load(Ordering::Relaxed),
            cached_tokens: self.cached_tokens.load(Ordering::Relaxed),
        }
    }
}

/// The boot-time memory bill, grouped for the dashboard (bytes; see [`MemBill::from_terms`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemBill {
    /// Weights kept for the whole run: text, vision, drafter.
    pub weights_bytes: u64,
    /// Per-slot KV state and what holds KV for reuse: K/V stores, rings, tails, drafter rings,
    /// state checkpoints, the shared-prefix pool.
    pub kv_bytes: u64,
    /// Scratch pools (text, vision).
    pub scratch_bytes: u64,
    /// The load safety net.
    pub safety_bytes: u64,
    /// Any term this grouping does not know (kept apart rather than mislabelled).
    pub other_bytes: u64,
}

impl MemBill {
    /// Group bill terms `(name, bytes)` by name. Known names: `weights.*`, `drafter.weights` →
    /// weights; `kv.*`, `drafter.rings`, `checkpoints`, `shared_prefix` → KV; `scratch.*` →
    /// scratch; `safety` → safety; anything else → other.
    pub fn from_terms<'a>(terms: impl IntoIterator<Item = (&'a str, u64)>) -> Self {
        let mut b = Self::default();
        for (name, bytes) in terms {
            let slot = if name.starts_with("weights.") || name == "drafter.weights" {
                &mut b.weights_bytes
            } else if name.starts_with("kv.")
                || matches!(name, "drafter.rings" | "checkpoints" | "shared_prefix")
            {
                &mut b.kv_bytes
            } else if name.starts_with("scratch.") {
                &mut b.scratch_bytes
            } else if name == "safety" {
                &mut b.safety_bytes
            } else {
                &mut b.other_bytes
            };
            *slot = slot.saturating_add(bytes);
        }
        b
    }

    pub fn total_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.kv_bytes)
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.safety_bytes)
            .saturating_add(self.other_bytes)
    }

    pub fn to_json(self) -> Value {
        json!({
            "weights_bytes": self.weights_bytes,
            "kv_bytes": self.kv_bytes,
            "scratch_bytes": self.scratch_bytes,
            "safety_bytes": self.safety_bytes,
            "other_bytes": self.other_bytes,
            "total_bytes": self.total_bytes(),
        })
    }
}

/// What the load resolved, reported after ready (the flags alone may leave them to the pack).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootInfo {
    pub kv_dtype: Option<&'static str>,
    pub act_dtype: Option<&'static str>,
    /// `None` when no drafter is loaded.
    pub drafter_dtype: Option<&'static str>,
    /// True only when a drafter is actually loaded.
    pub drafter: bool,
    pub bill: Option<MemBill>,
}

/// The run's settings as given on the command line (`None` where a flag was left to the pack).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunInfo {
    /// Last path component of `--model`.
    pub pack: String,
    pub kv_dtype: Option<&'static str>,
    pub act_dtype: Option<&'static str>,
    pub drafter_dtype: Option<&'static str>,
    /// False with `--no-drafter`. True means "allowed": a pack without `dflash2/` drafts nothing.
    pub drafter: bool,
    pub prefill_chunk: u32,
    pub prefix_disk: bool,
    pub mem_budget_bytes: Option<u64>,
}

impl RunInfo {
    pub fn from_args(args: &ServeArgs) -> Self {
        Self {
            pack: args
                .model
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            kv_dtype: args.kv_dtype.map(|d| d.as_str()),
            act_dtype: args.act_dtype.map(|d| d.as_str()),
            drafter_dtype: Some(args.drafter_dtype.unwrap_or_default().as_str()),
            drafter: !args.no_drafter,
            prefill_chunk: args.prefill_chunk,
            prefix_disk: args.prefix_cache_disk_bytes.is_some(),
            mem_budget_bytes: args.max_resident_mem_bytes,
        }
    }
}

/// Push one history sample now: one metrics snapshot and one ring push.
pub fn sample(state: &AppState) {
    let s = state.metrics.snapshot();
    state.history.push(Sample::from_snapshot(&s, unix_ms()));
}

/// Call [`sample`] every [`HISTORY_INTERVAL_MS`] for ever (spawn it on the HTTP runtime).
pub async fn run_sampler(state: Arc<AppState>) {
    let mut tick = tokio::time::interval(Duration::from_millis(HISTORY_INTERVAL_MS));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tick.tick().await;
        sample(&state);
    }
}

/// Mean committed tokens per speculative verify round: `(accepted + rounds) / rounds`
/// (each verify round emits its accepted draft tokens plus 1 bonus/corrected token).
/// Returns `None` when no verify rounds have run.
pub fn spec_tokens_per_round(accepted_tokens: u64, rounds: u64) -> Option<f64> {
    (rounds > 0).then(|| accepted_tokens.saturating_add(rounds) as f64 / rounds as f64)
}

/// The `/stats` body.
pub fn body(state: &AppState) -> Value {
    let s = state.metrics.snapshot();
    let info = state.run_info();
    let boot = state.boot_info();
    // After ready the resolved values win; before it (or with no boot info) the flags as given.
    let (kv_dtype, act_dtype, drafter_dtype, drafter) = match boot.as_ref() {
        Some(b) => (b.kv_dtype, b.act_dtype, b.drafter_dtype, Some(b.drafter)),
        None => (
            info.as_ref().and_then(|i| i.kv_dtype),
            info.as_ref().and_then(|i| i.act_dtype),
            info.as_ref().and_then(|i| i.drafter_dtype),
            info.as_ref().map(|i| i.drafter),
        ),
    };
    let config = json!({
        "pack": info.as_ref().map(|i| i.pack.clone()),
        "ctx_size": s.ctx_size,
        "slots": s.slots,
        "kv_dtype": kv_dtype,
        "act_dtype": act_dtype,
        "drafter_dtype": drafter_dtype,
        "drafter": drafter,
        "prefill_chunk": info.as_ref().map(|i| i.prefill_chunk),
        "prefix_disk": info.as_ref().map_or(s.prefix_disk_enabled, |i| i.prefix_disk || s.prefix_disk_enabled),
        "mem_budget_bytes": info.as_ref().and_then(|i| i.mem_budget_bytes),
    });
    let counters = json!({
        "ctx_size": s.ctx_size,
        "slots": s.slots,
        "prompt_tokens_total": s.prompt_tokens_total,
        "generation_tokens_total": s.generation_tokens_total,
        "request_success_total": s.request_success_total,
        "request_cancelled_total": s.request_cancelled_total,
        "num_requests_running": s.num_requests_running,
        "num_requests_waiting": s.num_requests_waiting,
        "kv_tokens_held": s.kv_tokens_held,
        "kv_cache_usage_perc": s.kv_cache_usage_perc,
        "generation_tokens_live": s.generation_tokens_live,
        "prefill_tokens_total": s.prefill_tokens_total,
        "prefill_tokens_live": s.prefill_tokens_live,
        "prefill_tokens_cached_total": s.prefill_tokens_cached,
        "requests_prefilling": s.requests_prefilling,
        "request_failed_total": s.request_failed_total,
        "request_rejected_total": s.request_rejected_total,
        "memory_mb": s.memory_mb,
        "spec_decode_num_drafts_total": s.spec_decode_num_drafts_total,
        "spec_decode_num_draft_tokens_total": s.spec_decode_num_draft_tokens_total,
        "spec_decode_num_accepted_tokens_total": s.spec_decode_num_accepted_tokens_total,
        "spec_decode_tokens_per_round": spec_tokens_per_round(
            s.spec_decode_num_accepted_tokens_total,
            s.spec_decode_num_drafts_total,
        ),
        "prefix_disk_enabled": s.prefix_disk_enabled,
        "prefix_disk_hits_total": s.prefix_disk_hits_total,
        "prefix_disk_misses_total": s.prefix_disk_misses_total,
        "prefix_disk_saved_total": s.prefix_disk_saved_total,
        "prefix_disk_restored_tokens_total": s.prefix_disk_restored_tokens_total,
        "prefix_disk_corrupt_total": s.prefix_disk_corrupt_total,
        "prefix_disk_evicted_total": s.prefix_disk_evicted_total,
        "kv_capacity": state.metrics.kv_capacity(),
        "free_slots": s.free_slots(),
    });
    let memory = json!({
        "footprint_bytes": footprint_bytes(&s),
        "peak_footprint_bytes": crate::mem::peak_footprint(),
        "host_available_bytes": crate::mem::host_available(),
        "bill": boot.and_then(|b| b.bill).map(MemBill::to_json),
    });
    let sums = state.recent.cache_sums();
    let samples: Vec<Value> = state
        .history
        .samples()
        .into_iter()
        .map(Sample::to_json)
        .collect();
    let recent: Vec<Value> = state.recent.rows().iter().map(RecentRow::to_json).collect();
    json!({
        "schema": SCHEMA,
        "now_unix_ms": unix_ms(),
        "uptime_s": state.uptime().as_secs(),
        "state": state.state().as_str(),
        "model": state.served_id(),
        "fingerprint": state.fingerprint,
        "config": config,
        "counters": counters,
        "memory": memory,
        "cache": {
            "prompt_tokens": sums.prompt_tokens,
            "cached_tokens": sums.cached_tokens,
        },
        "history": {
            "interval_ms": HISTORY_INTERVAL_MS,
            "columns": HISTORY_COLUMNS,
            "samples": samples,
        },
        "recent": recent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(i: usize) -> RecentRow {
        RecentRow {
            t_unix_ms: i as u64,
            id: format!("r{i}"),
            route: "chat",
            stream: false,
            effort: None,
            outcome: Outcome::Failed {
                code: "engine_error",
            },
        }
    }

    #[test]
    fn recent_keeps_the_last_64_newest_first() {
        let r = Recent::default();
        assert!(r.is_empty());
        for i in 0..70 {
            r.push(row(i));
        }
        assert_eq!(r.len(), RECENT_CAP);
        let rows = r.rows();
        assert_eq!(rows[0].id, "r69");
        assert_eq!(rows[RECENT_CAP - 1].id, "r6");
    }

    #[test]
    fn history_keeps_the_last_900_oldest_first() {
        let h = History::default();
        for i in 0..(HISTORY_CAP as u64 + 5) {
            h.push(Sample {
                t_unix_ms: i,
                generation_tokens_live: i,
                prefill_tokens_computed: 0,
                running: 0,
                waiting: 0,
                kv_tokens_held: 0,
                footprint_bytes: None,
                prefill_tokens_cached: i,
            });
        }
        let s = h.samples();
        assert_eq!(s.len(), HISTORY_CAP);
        assert_eq!(s[0].t_unix_ms, 5);
        assert_eq!(s[HISTORY_CAP - 1].t_unix_ms, HISTORY_CAP as u64 + 4);
    }

    #[test]
    fn a_sample_has_one_value_per_column_with_the_cached_counter_last() {
        let m = crate::metrics::Metrics::with_footprint_fn(8, 1, || None);
        m.on_prefill_chunk(10);
        m.on_prefill_cached(30);
        let v = Sample::from_snapshot(&m.snapshot(), 1).to_json();
        let a = v.as_array().unwrap();
        assert_eq!(a.len(), HISTORY_COLUMNS.len());
        assert_eq!(HISTORY_COLUMNS[7], "prefill_tokens_cached");
        assert_eq!(a[2], 10);
        assert_eq!(a[7], 30);
    }

    #[test]
    fn a_failed_row_has_no_numbers() {
        let v = row(1).to_json();
        assert_eq!(v["error"], "engine_error");
        assert!(v["gen_n"].is_null() && v["slot"].is_null() && v["finish"].is_null());
    }

    #[test]
    fn the_bill_groups_every_term_and_adds_up() {
        // The names `model_inkling2::bill` uses, plus one this grouping does not know.
        let terms = [
            ("weights.text", 100),
            ("weights.vision", 20),
            ("drafter.weights", 3),
            ("kv.full", 400),
            ("kv.rings", 40),
            ("kv.tails", 4),
            ("drafter.rings", 5),
            ("checkpoints", 60),
            ("shared_prefix", 70),
            ("scratch.text", 7),
            ("scratch.vision", 1),
            ("safety", 9),
            ("something.new", 2),
        ];
        let b = MemBill::from_terms(terms);
        assert_eq!(b.weights_bytes, 123);
        assert_eq!(b.kv_bytes, 579);
        assert_eq!(b.scratch_bytes, 8);
        assert_eq!(b.safety_bytes, 9);
        assert_eq!(b.other_bytes, 2);
        let sum: u64 = terms.iter().map(|t| t.1).sum();
        assert_eq!(b.total_bytes(), sum);
        let v = b.to_json();
        let parts: u64 = [
            "weights_bytes",
            "kv_bytes",
            "scratch_bytes",
            "safety_bytes",
            "other_bytes",
        ]
        .iter()
        .map(|k| v[*k].as_u64().unwrap())
        .sum();
        assert_eq!(parts, v["total_bytes"].as_u64().unwrap());
        assert_eq!(v["total_bytes"], sum);
    }

    #[test]
    fn cache_sums_count_finished_requests_only() {
        let r = Recent::default();
        r.push(row(1));
        assert_eq!(r.cache_sums(), CacheSums::default());
        let t = TurnTimings {
            wait_ms: 0.0,
            prompt_n: 1000,
            cached_n: 600,
            prompt_ms: 0.0,
            predicted_n: 1,
            predicted_ms: 0.0,
            reasoning_tokens: 0,
            forced_tokens: 0,
            draft_n: 0,
            draft_accepted_n: 0,
            slot_id: 0,
            think_landing_stage: None,
            loop_guard_tripped: false,
            reasoning_conf: None,
        };
        for i in 0..(RECENT_CAP + 3) {
            r.push(RecentRow {
                outcome: Outcome::Done {
                    finish: "stop",
                    timings: t,
                },
                ..row(i)
            });
        }
        // The ring forgets, the sums do not.
        assert_eq!(r.len(), RECENT_CAP);
        let n = (RECENT_CAP + 3) as u64;
        assert_eq!(
            r.cache_sums(),
            CacheSums {
                prompt_tokens: 1000 * n,
                cached_tokens: 600 * n
            }
        );
    }

    #[test]
    fn footprint_round_trips_through_memory_mb() {
        let bytes: u64 = 37_123_456_789;
        let mut s =
            crate::metrics::Metrics::with_footprint_fn(8, 1, move || Some(bytes)).snapshot();
        assert_eq!(footprint_bytes(&s), Some(bytes));
        s.memory_mb = 0.0;
        assert_eq!(footprint_bytes(&s), None);
    }

    #[test]
    fn spec_tokens_per_round_includes_bonus_token_and_guards_zero() {
        assert_eq!(spec_tokens_per_round(0, 0), None);
        assert_eq!(spec_tokens_per_round(10, 0), None);
        assert_eq!(spec_tokens_per_round(0, 10), Some(1.0));
        assert!((spec_tokens_per_round(36, 10).unwrap() - 4.6).abs() < 1e-12);
    }
}
