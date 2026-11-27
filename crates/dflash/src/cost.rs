//! Per-round verify, draft, and commit cost tracking.
//!
//! Exponential moving average (weight 0.10, at least 3 samples before trusting a cell) of verify
//! time in milliseconds by total rows (`1..=16`) and context bucket (`< 4K`, `4K..32K`, `≥ 32K`),
//! plus separate EMAs for draft time and commit time by accepted rows. Pure host code, driven by
//! caller-supplied durations so tests need no wall clock.

/// Maximum verify rows tracked in the table (1..=16; EI verifies 1..=8, E6 groups up to 16).
pub const MAX_VERIFY_ROWS: usize = 16;

/// EMA smoothing weight for new samples (E6 §8.1).
pub const EMA_ALPHA: f64 = 0.10;

/// Minimum samples before a cell is trusted over the fallback line (E6 §8.1).
pub const MIN_SAMPLES: u32 = 3;

/// Context length buckets (E6 §8.1): `< 4K`, `4K..32K`, `≥ 32K`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CtxBucket {
    Short = 0,
    Medium = 1,
    Long = 2,
}

impl CtxBucket {
    pub const COUNT: usize = 3;

    pub fn of(ctx_len: u64) -> Self {
        if ctx_len < 4_096 {
            CtxBucket::Short
        } else if ctx_len < 32_768 {
            CtxBucket::Medium
        } else {
            CtxBucket::Long
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    ema_ms: f64,
    samples: u32,
}

impl Cell {
    fn record(&mut self, ms: f64) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        if self.samples == 0 {
            self.ema_ms = ms;
        } else {
            self.ema_ms = (1.0 - EMA_ALPHA) * self.ema_ms + EMA_ALPHA * ms;
        }
        self.samples = self.samples.saturating_add(1);
    }

    fn trusted(&self) -> Option<f64> {
        (self.samples >= MIN_SAMPLES).then_some(self.ema_ms)
    }

    fn any(&self) -> Option<f64> {
        (self.samples > 0).then_some(self.ema_ms)
    }
}

/// Live round-cost model (E6 §8.1): verify ms by `(bucket, rows)`, draft ms, and commit ms.
#[derive(Clone, Debug)]
pub struct CostTable {
    /// `[bucket][rows - 1]` for `rows in 1..=MAX_VERIFY_ROWS`.
    verify: [[Cell; MAX_VERIFY_ROWS]; CtxBucket::COUNT],
    draft: Cell,
    /// `[accepted]` for `accepted in 0..=MAX_VERIFY_ROWS`.
    commit: [Cell; MAX_VERIFY_ROWS + 1],
    /// Fallback linear model `fixed + per_row * rows` when a cell has `< MIN_SAMPLES`.
    fallback_fixed_ms: f64,
    fallback_per_row_ms: f64,
}

impl Default for CostTable {
    fn default() -> Self {
        Self::new(0.0, 1.0)
    }
}

impl CostTable {
    /// Create an empty cost table with fallback line `fixed_ms + per_row_ms * rows`.
    pub fn new(fixed_ms: f64, per_row_ms: f64) -> Self {
        Self {
            verify: [[Cell::default(); MAX_VERIFY_ROWS]; CtxBucket::COUNT],
            draft: Cell::default(),
            commit: [Cell::default(); MAX_VERIFY_ROWS + 1],
            fallback_fixed_ms: fixed_ms.max(0.0),
            fallback_per_row_ms: per_row_ms.max(0.0),
        }
    }

    /// Record a verify forward of `rows` (`1..=16`) at context length `ctx_len`.
    pub fn record_verify(&mut self, ctx_len: u64, rows: usize, ms: f64) {
        if (1..=MAX_VERIFY_ROWS).contains(&rows) {
            let b = CtxBucket::of(ctx_len) as usize;
            self.verify[b][rows - 1].record(ms);
        }
    }

    /// Record one drafter round time in milliseconds.
    pub fn record_draft(&mut self, ms: f64) {
        self.draft.record(ms);
    }

    /// Record one commit time for `kept` committed rows (`0..=16`).
    pub fn record_commit(&mut self, kept: usize, ms: f64) {
        if kept <= MAX_VERIFY_ROWS {
            self.commit[kept].record(ms);
        }
    }

    /// Update the fallback `fixed + per_row * rows` line.
    pub fn set_fallback(&mut self, fixed_ms: f64, per_row_ms: f64) {
        if fixed_ms.is_finite() && fixed_ms >= 0.0 {
            self.fallback_fixed_ms = fixed_ms;
        }
        if per_row_ms.is_finite() && per_row_ms >= 0.0 {
            self.fallback_per_row_ms = per_row_ms;
        }
    }

    /// Estimated verify ms for `rows` at `ctx_len`: trusted cell EMA, else the fallback line.
    pub fn verify_ms(&self, ctx_len: u64, rows: usize) -> f64 {
        let r = rows.clamp(1, MAX_VERIFY_ROWS);
        let b = CtxBucket::of(ctx_len) as usize;
        if let Some(ms) = self.verify[b][r - 1].trusted() {
            return ms;
        }
        // If we have a trusted 1-row reading in this bucket and a fallback slope, anchor to it.
        if r == 1
            && let Some(ms) = self.verify[b][0].any()
        {
            return ms;
        }
        self.fallback_fixed_ms + self.fallback_per_row_ms * r as f64
    }

    /// Trusted EMA for `(bucket, rows)`, if at least `MIN_SAMPLES` were recorded.
    pub fn verify_cell(&self, bucket: CtxBucket, rows: usize) -> Option<f64> {
        if !(1..=MAX_VERIFY_ROWS).contains(&rows) {
            return None;
        }
        self.verify[bucket as usize][rows - 1].trusted()
    }

    /// Estimated draft ms (trusted EMA, else any sample, else 0.0).
    pub fn draft_ms(&self) -> f64 {
        self.draft
            .trusted()
            .or_else(|| self.draft.any())
            .unwrap_or(0.0)
    }

    /// Estimated commit ms for `kept` rows (trusted EMA, else any sample, else 0.0).
    pub fn commit_ms(&self, kept: usize) -> f64 {
        let k = kept.min(MAX_VERIFY_ROWS);
        self.commit[k]
            .trusted()
            .or_else(|| self.commit[k].any())
            .unwrap_or(0.0)
    }

    /// Total estimated ms for a verify round of `rows` rows (root + `rows - 1` drafts).
    pub fn round_ms(&self, ctx_len: u64, rows: usize, expected_keep: usize) -> f64 {
        self.draft_ms() + self.verify_ms(ctx_len, rows) + self.commit_ms(expected_keep)
    }

    /// Sample count for `(bucket, rows)`.
    pub fn verify_samples(&self, bucket: CtxBucket, rows: usize) -> u32 {
        if !(1..=MAX_VERIFY_ROWS).contains(&rows) {
            return 0;
        }
        self.verify[bucket as usize][rows - 1].samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_buckets_split_at_4k_and_32k() {
        assert_eq!(CtxBucket::of(0), CtxBucket::Short);
        assert_eq!(CtxBucket::of(4095), CtxBucket::Short);
        assert_eq!(CtxBucket::of(4096), CtxBucket::Medium);
        assert_eq!(CtxBucket::of(32767), CtxBucket::Medium);
        assert_eq!(CtxBucket::of(32768), CtxBucket::Long);
    }

    #[test]
    fn cell_needs_min_samples_before_replacing_fallback() {
        let mut ct = CostTable::new(10.0, 2.0);
        assert_eq!(ct.verify_ms(100, 4), 18.0);
        assert_eq!(ct.verify_cell(CtxBucket::Short, 4), None);

        ct.record_verify(100, 4, 25.0);
        ct.record_verify(100, 4, 25.0);
        assert_eq!(ct.verify_samples(CtxBucket::Short, 4), 2);
        assert_eq!(ct.verify_cell(CtxBucket::Short, 4), None);
        assert_eq!(ct.verify_ms(100, 4), 18.0, "still fallback below 3 samples");

        ct.record_verify(100, 4, 25.0);
        assert_eq!(ct.verify_samples(CtxBucket::Short, 4), 3);
        assert!((ct.verify_ms(100, 4) - 25.0).abs() < 1e-9);
        // Other buckets are unaffected.
        assert_eq!(ct.verify_ms(8000, 4), 18.0);
    }

    #[test]
    fn ema_tracks_with_alpha_0_10() {
        let mut ct = CostTable::default();
        ct.record_verify(50, 8, 20.0);
        ct.record_verify(50, 8, 30.0);
        // After 2nd: 0.9 * 20 + 0.1 * 30 = 21.0
        ct.record_verify(50, 8, 30.0);
        // After 3rd: 0.9 * 21 + 0.1 * 30 = 21.9
        let got = ct.verify_ms(50, 8);
        assert!((got - 21.9).abs() < 1e-9, "got {got}");
    }

    #[test]
    fn draft_commit_and_round_sum() {
        let mut ct = CostTable::new(5.0, 3.0);
        for _ in 0..3 {
            ct.record_draft(4.0);
            ct.record_verify(100, 5, 22.0);
            ct.record_commit(3, 1.5);
        }
        assert!((ct.round_ms(100, 5, 3) - 27.5).abs() < 1e-9);
    }
}
