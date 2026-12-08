//! Clean-room in-engine real-time reasoning loop detector (`T3`).
//!
//! Monitors **free** (non-forced) reasoning token IDs inside `State::Thinking` and detects two
//! failure modes in O(1) amortized time per token with `< 3 KiB` RAM per slot (zero extra heap
//! allocations inside the detector):
//! 1. **Exact periodic cycle (Rule 1):** A `512`-token ring buffer with incremental run-length
//!    tracking for every period `P ∈ 4..=128`. Trips when `tok[t] == tok[t - P]` holds
//!    continuously for `>= max(96, 3 * P)` consecutive tokens after at least
//!    [`MIN_REASONING_TOKENS`] (`256`) reasoning tokens have been observed.
//! 2. **Sustained low-novelty 6-gram rumination (Rule 2):** Partitions observed reasoning tokens
//!    into consecutive disjoint `256`-token windows (`251` overlapping 6-grams hashed to `u64`).
//!    Trips only when `unique_6grams / 251.0 < 0.22` in **two consecutive disjoint windows**
//!    (`512` tokens total — immune to single repetitive code blocks, tables, or JSON arrays).
//!
//! Once tripped (or externally disarmed), [`LoopDetector`] permanently ignores further tokens so
//! injected cue/close tokens can never re-trip.

use crate::sampler::splitmix64;

/// Default clean-room wrap-up cue injected into reasoning when a loop is detected before closing.
pub const LOOP_BREAK_CUE: &str = "\n\n[Note: repetitive reasoning loop detected; stopping exploration and giving the final answer or tool call now.]\n";

/// Minimum number of free reasoning tokens observed before loop-guard is allowed to trip.
pub const MIN_REASONING_TOKENS: u64 = 256;

/// Power-of-two ring buffer length holding the most recent reasoning token IDs.
pub const RING_LEN: usize = 512;
const RING_MASK: usize = RING_LEN - 1;

/// Shortest exact cycle period tracked directly (periods 1, 2, 3 are also caught as 4, 4, 6).
pub const MIN_PERIOD: usize = 4;

/// Longest exact cycle period tracked (`128 + 3 * 128 = 512 == RING_LEN`).
pub const MAX_PERIOD: usize = 128;

/// Minimum consecutive `tok[t] == tok[t - P]` run length required for Rule 1.
pub const MIN_CYCLE_TOKENS: usize = 96;

/// Minimum number of repeated full cycles (`tok[t] == tok[t - P]` for `>= 3 * P`) for Rule 1.
pub const MIN_CYCLE_REPEATS: usize = 3;

/// Number of periods tracked in `MIN_PERIOD..=MAX_PERIOD`.
const PERIOD_COUNT: usize = MAX_PERIOD - MIN_PERIOD + 1;

/// Disjoint token window size for Rule 2 low-novelty 6-gram rumination detection.
pub const NOVELTY_WINDOW: usize = 256;

/// N-gram width for Rule 2.
pub const NGRAM_LEN: usize = 6;

/// Number of overlapping 6-grams inside one [`NOVELTY_WINDOW`]-token window (`256 - 6 + 1 = 251`).
pub const NGRAMS_PER_WINDOW: usize = NOVELTY_WINDOW - NGRAM_LEN + 1;

/// Unique 6-gram ratio threshold below which a window counts as low-novelty rumination.
pub const LOW_NOVELTY_RATIO: f64 = 0.22;

/// Number of consecutive disjoint low-novelty windows required before Rule 2 trips.
pub const CONSECUTIVE_LOW_NOVELTY_WINDOWS: u8 = 2;

/// Per-request loop-guard configuration carried on [`crate::output::OutputConfig`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoopGuardConfig {
    /// Pre-tokenized clean-room loop-break cue (ordinary token IDs, no added/special tokens).
    pub cue_ids: Vec<u32>,
    /// Optional single-token newline ID appended after `</think>` on Qwen4 close when
    /// `think_budget` is absent.
    pub newline_id: Option<u32>,
}

/// Which rule triggered [`LoopDetector`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopReason {
    /// Exact periodic cycle of period `period` (`4..=128`) matching `tok[t] == tok[t - period]`
    /// for `run_len >= max(96, 3 * period)` consecutive tokens.
    ExactCycle { period: usize, run_len: usize },
    /// Two consecutive disjoint 256-token reasoning windows both fell below `0.22` unique 6-gram
    /// ratio (`prev_unique / 251 < 0.22` and `curr_unique / 251 < 0.22`).
    LowNovelty {
        prev_unique: usize,
        curr_unique: usize,
    },
}

/// Real-time reasoning loop detector (`~2.3 KiB` fixed state, zero internal heap allocations).
#[derive(Clone, Debug)]
pub struct LoopDetector {
    ring: [u32; RING_LEN],
    period_runs: [u16; PERIOD_COUNT],
    observed: u64,
    window_fill: u16,
    low_novelty_streak: u8,
    prev_window_unique: u16,
    disarmed: bool,
    tripped: Option<LoopReason>,
}

impl Default for LoopDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopDetector {
    /// Create a fresh, armed detector.
    pub fn new() -> Self {
        Self {
            ring: [0; RING_LEN],
            period_runs: [0; PERIOD_COUNT],
            observed: 0,
            window_fill: 0,
            low_novelty_streak: 0,
            prev_window_unique: 0,
            disarmed: false,
            tripped: None,
        }
    }

    /// Clear sliding-window history while preserving tripped/disarmed state if already tripped.
    pub fn reset_window(&mut self) {
        self.period_runs.fill(0);
        self.window_fill = 0;
        self.low_novelty_streak = 0;
        self.prev_window_unique = 0;
    }

    /// Permanently disarm the detector without marking it tripped (e.g. when Stage 3 budget close
    /// or external `trigger_early_close()` already ended reasoning).
    pub fn disarm(&mut self) {
        self.disarmed = true;
    }

    /// True iff the detector tripped on a reasoning loop during this turn.
    pub fn is_tripped(&self) -> bool {
        self.tripped.is_some()
    }

    /// The rule that tripped this detector, if any.
    pub fn reason(&self) -> Option<LoopReason> {
        self.tripped
    }

    /// Number of free reasoning tokens observed so far.
    pub fn observed(&self) -> u64 {
        self.observed
    }

    /// Observe one free (non-forced) reasoning token ID.
    ///
    /// Returns `Some(reason)` on the exact token that trips either Rule 1 or Rule 2, and
    /// permanently disarms itself so subsequent tokens (including forced cues) return `None`.
    pub fn observe(&mut self, token: u32) -> Option<LoopReason> {
        if self.disarmed || self.tripped.is_some() {
            return None;
        }

        let pos = self.observed as usize;
        self.ring[pos & RING_MASK] = token;
        self.observed = self.observed.saturating_add(1);

        // Rule 1: exact periodic cycle detection across P in 4..=128 via incremental run-length
        // counters. Bounded constant 125 comparisons/token, zero hash collisions, exact.
        let mut exact_hit: Option<LoopReason> = None;
        let max_p = pos.min(MAX_PERIOD);
        if max_p >= MIN_PERIOD {
            let can_trip = self.observed >= MIN_REASONING_TOKENS;
            for p in MIN_PERIOD..=max_p {
                let prev = self.ring[pos.wrapping_sub(p) & RING_MASK];
                let slot = &mut self.period_runs[p - MIN_PERIOD];
                if token == prev {
                    *slot = slot.saturating_add(1);
                    if can_trip && exact_hit.is_none() {
                        let need = MIN_CYCLE_TOKENS.max(MIN_CYCLE_REPEATS * p);
                        if usize::from(*slot) >= need {
                            exact_hit = Some(LoopReason::ExactCycle {
                                period: p,
                                run_len: usize::from(*slot),
                            });
                        }
                    }
                } else {
                    *slot = 0;
                }
            }
        }
        if let Some(reason) = exact_hit {
            self.tripped = Some(reason);
            self.disarmed = true;
            return Some(reason);
        }

        // Rule 2: disjoint 256-token window unique 6-gram ratio (< 0.22 for 2 consecutive windows).
        self.window_fill += 1;
        if usize::from(self.window_fill) == NOVELTY_WINDOW {
            self.window_fill = 0;
            let unique = self.count_window_unique_6grams(pos);
            let ratio = (unique as f64) / (NGRAMS_PER_WINDOW as f64);
            if ratio < LOW_NOVELTY_RATIO {
                let prev_unique = usize::from(self.prev_window_unique);
                self.low_novelty_streak = self.low_novelty_streak.saturating_add(1);
                self.prev_window_unique = unique as u16;
                if self.low_novelty_streak >= CONSECUTIVE_LOW_NOVELTY_WINDOWS
                    && self.observed >= MIN_REASONING_TOKENS
                {
                    let reason = LoopReason::LowNovelty {
                        prev_unique,
                        curr_unique: unique,
                    };
                    self.tripped = Some(reason);
                    self.disarmed = true;
                    return Some(reason);
                }
            } else {
                self.low_novelty_streak = 0;
                self.prev_window_unique = unique as u16;
            }
        }

        None
    }

    fn count_window_unique_6grams(&self, end_pos: usize) -> usize {
        let start = end_pos + 1 - NOVELTY_WINDOW;
        let mut hashes = [0u64; NGRAMS_PER_WINDOW];
        for (k, slot) in hashes.iter_mut().enumerate() {
            let b = start + k;
            let w = [
                self.ring[b & RING_MASK],
                self.ring[(b + 1) & RING_MASK],
                self.ring[(b + 2) & RING_MASK],
                self.ring[(b + 3) & RING_MASK],
                self.ring[(b + 4) & RING_MASK],
                self.ring[(b + 5) & RING_MASK],
            ];
            *slot = hash_6gram(w);
        }
        hashes.sort_unstable();
        let mut unique = 1usize;
        for i in 1..NGRAMS_PER_WINDOW {
            if hashes[i] != hashes[i - 1] {
                unique += 1;
            }
        }
        unique
    }
}

#[inline]
fn hash_6gram(w: [u32; NGRAM_LEN]) -> u64 {
    let a = (u64::from(w[0]) << 32) | u64::from(w[1]);
    let b = (u64::from(w[2]) << 32) | u64::from(w[3]);
    let c = (u64::from(w[4]) << 32) | u64::from(w[5]);
    let mut h = splitmix64(a ^ 0x9E37_79B9_7F4A_7C15);
    h = splitmix64(h ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    splitmix64(h ^ c.wrapping_mul(0x94D0_49BB_1331_11EB))
}
