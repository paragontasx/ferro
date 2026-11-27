//! Per-request speculative decoding gate.
//!
//! Turns drafting off when rounds cost more wall ms per emitted token than plain decoding (beyond
//! `GATE_MARGIN`), while keeping taps/ring updated so periodic trials can turn it back on.
//!
//! States: `rounds → probe → rounds`, `rounds → plain → trial → rounds | plain`.
//! All timing is passed in as `f64` milliseconds (no wall clock inside), so unit tests are
//! completely deterministic.

/// Drafting must beat `plain_ms_per_tok * (1 + GATE_MARGIN)` (5%, E6 §8.4, EI §9.5).
pub const GATE_MARGIN: f64 = 0.05;
/// Rounds observed before deciding to leave `rounds` or `trial` (E6 §8.4, EI §9.5).
pub const GATE_WINDOW: usize = 8;
/// Exponential decay per round/tick inside the gate's running averages (E6 §8.4, EI §9.5).
pub const GATE_DECAY: f64 = 0.95;
/// Plain ticks in a `probe` stint; the first tick is not priced (E6 §8.4, EI §9.5).
pub const GATE_PROBE_TICKS: usize = 3;
/// Emitted tokens between periodic plain-price reprobes (E6 §8.4, EI §9.5).
pub const GATE_REPROBE_TOKENS: u64 = 512;
/// Plain tokens before the first retrial after dropping to `plain`; doubles up to
/// [`GATE_REPROBE_TOKENS`] on failed trials (E6 §8.4).
pub const GATE_RETRIAL_TOKENS: u64 = 64;
/// Inkling 2 serving gate margin (15% headroom absorbs creative-prose variance at `T = 1.0`).
pub const GATE_INKLING_MARGIN: f64 = 0.15;
/// Inkling 2 serving gate evaluation window (rounds per stint before deciding to drop to `plain`).
pub const GATE_INKLING_WINDOW: usize = 16;
/// Inkling 2 serving gate initial plain-token cooldown before retrial.
pub const GATE_INKLING_RETRIAL_TOKENS: u64 = 32;
/// Inkling 2 serving gate maximum plain-token cooldown between retrials (`32 → 64 → 128`).
pub const GATE_INKLING_RETRIAL_CAP_TOKENS: u64 = 128;

/// Outlier spike multiplier: once a stint has an established EMA, a single round (or plain tick)
/// slower than `OUTLIER_MULT × ema` is clamped so transient OS scheduling preemptions cannot
/// falsely trip the gate.
const OUTLIER_MULT: f64 = 2.5;
/// Early-stint spike ceiling (before 2 rounds establish a round EMA) in multiples of the known
/// plain token time.
const EARLY_ROUND_PLAIN_MULT: f64 = 8.0;

/// Gate state machine states (E6 §8.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateState {
    Rounds,
    Probe,
    Plain,
    Trial,
}

impl GateState {
    pub fn as_str(self) -> &'static str {
        match self {
            GateState::Rounds => "rounds",
            GateState::Probe => "probe",
            GateState::Plain => "plain",
            GateState::Trial => "trial",
        }
    }
}

/// Tunable gate parameters (defaults are the plan's pinned constants).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateConfig {
    pub margin: f64,
    pub window: usize,
    pub decay: f64,
    pub probe_ticks: usize,
    pub reprobe_tokens: u64,
    pub retrial_tokens: u64,
    pub retrial_cap_tokens: u64,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            margin: GATE_MARGIN,
            window: GATE_WINDOW,
            decay: GATE_DECAY,
            probe_ticks: GATE_PROBE_TICKS,
            reprobe_tokens: GATE_REPROBE_TOKENS,
            retrial_tokens: GATE_RETRIAL_TOKENS,
            retrial_cap_tokens: GATE_REPROBE_TOKENS,
        }
    }
}

impl GateConfig {
    /// Serving defaults for Inkling 2 + DFlash2: wider evaluation window (`16` rounds), gentler
    /// headroom (`15%`), and bounded retrial backoff (`32 → 64 → 128` plain tokens) so creative
    /// `T = 1.0` prose bursts do not trip drafting off for hundreds of tokens.
    pub fn inkling_default() -> Self {
        Self {
            margin: GATE_INKLING_MARGIN,
            window: GATE_INKLING_WINDOW,
            decay: GATE_DECAY,
            probe_ticks: GATE_PROBE_TICKS,
            reprobe_tokens: GATE_REPROBE_TOKENS,
            retrial_tokens: GATE_INKLING_RETRIAL_TOKENS,
            retrial_cap_tokens: GATE_INKLING_RETRIAL_CAP_TOKENS,
        }
    }
}

/// Per-request speculative decoding gate.
#[derive(Clone, Debug)]
pub struct Gate {
    cfg: GateConfig,
    state: GateState,
    /// Locked-on mode for tests that want every tick drafted regardless of timing.
    always_on: bool,
    /// Decayed sum of round ms in the current `Rounds` / `Trial` stint.
    round_ms: f64,
    /// Decayed sum of round weights in the current `Rounds` / `Trial` stint (for EMA outlier clamp).
    round_weight: f64,
    /// Decayed sum of emitted tokens in the current `Rounds` / `Trial` stint.
    round_tokens: f64,
    /// Rounds recorded in the current `Rounds` / `Trial` stint.
    stint_rounds: usize,
    /// Decayed plain ms per token (known after the first priced probe tick).
    plain_ms: f64,
    plain_weight: f64,
    /// Ticks elapsed in the current `Probe` stint (tick 1 is not priced).
    probe_ticks: usize,
    /// Emitted tokens since the last completed probe.
    tokens_since_probe: u64,
    /// Emitted plain tokens in the current `Plain` stint.
    plain_tokens: u64,
    /// Current retrial threshold (starts at `cfg.retrial_tokens`, doubles up to `retrial_cap_tokens`).
    retrial_after: u64,
}

impl Default for Gate {
    fn default() -> Self {
        Self::new(GateConfig::default())
    }
}

impl Gate {
    pub fn new(cfg: GateConfig) -> Self {
        let retrial = cfg.retrial_tokens.max(1);
        Self {
            cfg,
            state: GateState::Rounds,
            always_on: false,
            round_ms: 0.0,
            round_weight: 0.0,
            round_tokens: 0.0,
            stint_rounds: 0,
            plain_ms: 0.0,
            plain_weight: 0.0,
            probe_ticks: 0,
            tokens_since_probe: 0,
            plain_tokens: 0,
            retrial_after: retrial,
        }
    }

    /// A gate that always permits drafting (for deterministic exactness tests).
    pub fn always_draft() -> Self {
        Self {
            always_on: true,
            ..Self::default()
        }
    }

    pub fn state(&self) -> GateState {
        self.state
    }

    pub fn config(&self) -> GateConfig {
        self.cfg
    }

    /// Whether the next decode tick should attempt a draft round (`Rounds` or `Trial`).
    pub fn should_draft(&self) -> bool {
        self.always_on || matches!(self.state, GateState::Rounds | GateState::Trial)
    }

    /// Current estimated plain ms per token, if probed at least once.
    pub fn plain_ms_per_tok(&self) -> Option<f64> {
        (self.plain_weight > 0.0).then_some(self.plain_ms / self.plain_weight)
    }

    /// Current estimated round ms per emitted token in this stint, if any rounds ran.
    pub fn round_ms_per_tok(&self) -> Option<f64> {
        (self.round_tokens > 0.0).then_some(self.round_ms / self.round_tokens)
    }

    /// Current plain-token threshold before the next trial.
    pub fn retrial_after(&self) -> u64 {
        self.retrial_after
    }

    fn rounds_pay(&self) -> bool {
        match (self.round_ms_per_tok(), self.plain_ms_per_tok()) {
            (Some(r), Some(p)) => r <= p * (1.0 + self.cfg.margin),
            _ => true,
        }
    }

    fn update_plain_price(&mut self, wall_ms: f64) {
        if !wall_ms.is_finite() || wall_ms < 0.0 {
            return;
        }
        let mut eff_ms = wall_ms;
        if self.plain_weight >= 1.5 {
            let cap = (self.plain_ms / self.plain_weight) * OUTLIER_MULT;
            if cap > 0.0 {
                eff_ms = eff_ms.min(cap);
            }
        }
        let d = self.cfg.decay;
        self.plain_ms = self.plain_ms * d + eff_ms;
        self.plain_weight = self.plain_weight * d + 1.0;
    }

    fn reset_round_window(&mut self) {
        self.round_ms = 0.0;
        self.round_weight = 0.0;
        self.round_tokens = 0.0;
        self.stint_rounds = 0;
    }

    /// Record a completed speculative round that took `wall_ms` and emitted `emitted_tokens` (≥ 1).
    pub fn record_round(&mut self, wall_ms: f64, emitted_tokens: u64) {
        if self.always_on || !wall_ms.is_finite() || wall_ms < 0.0 || emitted_tokens == 0 {
            return;
        }
        let mut eff_ms = wall_ms;
        if self.stint_rounds >= 2 && self.round_weight > 0.0 {
            let cap = (self.round_ms / self.round_weight) * OUTLIER_MULT;
            if cap > 0.0 {
                eff_ms = eff_ms.min(cap);
            }
        } else if let Some(p) = self.plain_ms_per_tok()
            && p > 0.0
        {
            eff_ms = eff_ms.min(p * EARLY_ROUND_PLAIN_MULT);
        }
        let d = self.cfg.decay;
        self.round_ms = self.round_ms * d + eff_ms;
        self.round_weight = self.round_weight * d + 1.0;
        self.round_tokens = self.round_tokens * d + emitted_tokens as f64;
        self.stint_rounds += 1;
        self.tokens_since_probe = self.tokens_since_probe.saturating_add(emitted_tokens);

        match self.state {
            GateState::Rounds => {
                if self.plain_ms_per_tok().is_none() {
                    if self.stint_rounds >= self.cfg.window {
                        self.state = GateState::Probe;
                        self.probe_ticks = 0;
                    }
                } else if self.stint_rounds >= self.cfg.window && !self.rounds_pay() {
                    self.state = GateState::Plain;
                    self.plain_tokens = 0;
                } else if self.tokens_since_probe >= self.cfg.reprobe_tokens {
                    self.state = GateState::Probe;
                    self.probe_ticks = 0;
                }
            }
            GateState::Trial => {
                if self.stint_rounds >= self.cfg.window {
                    if self.rounds_pay() {
                        self.state = GateState::Rounds;
                        self.retrial_after = self.cfg.retrial_tokens.max(1);
                        self.reset_round_window();
                    } else {
                        self.state = GateState::Plain;
                        self.plain_tokens = 0;
                        let cap = self.cfg.retrial_cap_tokens.max(self.cfg.retrial_tokens);
                        self.retrial_after = self.retrial_after.saturating_mul(2).min(cap);
                    }
                }
            }
            GateState::Probe | GateState::Plain => {}
        }
    }

    /// Record a plain decode tick (1 emitted token) that took `wall_ms`.
    pub fn record_plain(&mut self, wall_ms: f64) {
        if self.always_on || !wall_ms.is_finite() || wall_ms < 0.0 {
            return;
        }
        match self.state {
            GateState::Probe => {
                self.probe_ticks += 1;
                // The first probe tick is not priced (E6 §8.4).
                if self.probe_ticks >= 2 {
                    self.update_plain_price(wall_ms);
                }
                if self.probe_ticks >= self.cfg.probe_ticks.max(2) {
                    self.tokens_since_probe = 0;
                    if self.stint_rounds >= self.cfg.window && !self.rounds_pay() {
                        self.state = GateState::Plain;
                        self.plain_tokens = 0;
                    } else {
                        self.state = GateState::Rounds;
                        self.reset_round_window();
                    }
                }
            }
            GateState::Plain => {
                self.update_plain_price(wall_ms);
                self.plain_tokens = self.plain_tokens.saturating_add(1);
                if self.plain_tokens >= self.retrial_after {
                    self.state = GateState::Trial;
                    self.reset_round_window();
                }
            }
            GateState::Rounds | GateState::Trial => {
                // Plain tick forced externally (e.g. budget_left == 1); refresh plain estimate gently.
                self.tokens_since_probe = self.tokens_since_probe.saturating_add(1);
                self.update_plain_price(wall_ms);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_probe_rounds_when_drafting_pays() {
        let mut g = Gate::default();
        assert_eq!(g.state(), GateState::Rounds);
        assert!(g.should_draft());

        // 8 rounds at 30 ms / 3 tokens = 10 ms/tok -> enters Probe because plain price is unknown.
        for _ in 0..GATE_WINDOW {
            g.record_round(30.0, 3);
        }
        assert_eq!(g.state(), GateState::Probe);
        assert!(!g.should_draft());

        // Tick 1 of probe is NOT priced (even if huge).
        g.record_plain(999.0);
        assert_eq!(g.plain_ms_per_tok(), None);
        assert_eq!(g.state(), GateState::Probe);

        // Ticks 2 and 3 set plain baseline at 15 ms/tok -> 10 <= 15 * 1.05 -> back to Rounds.
        g.record_plain(15.0);
        assert_eq!(g.state(), GateState::Probe);
        g.record_plain(15.0);
        assert_eq!(g.state(), GateState::Rounds);
        assert!(g.should_draft());
        assert!((g.plain_ms_per_tok().unwrap() - 15.0).abs() < 1e-9);
    }

    #[test]
    fn slow_rounds_drop_to_plain_then_retrial_doubles_up_to_512() {
        let mut g = Gate::default();
        // 8 slow rounds at 20 ms / 1 token = 20 ms/tok.
        for _ in 0..GATE_WINDOW {
            g.record_round(20.0, 1);
        }
        assert_eq!(g.state(), GateState::Probe);
        // Probe shows plain = 10 ms/tok -> 20 > 10 * 1.05 -> drops directly to Plain.
        g.record_plain(100.0); // unpriced
        g.record_plain(10.0);
        g.record_plain(10.0);
        assert_eq!(g.state(), GateState::Plain);
        assert_eq!(g.retrial_after(), 64);

        // Expect retrial backoff: 64 -> 128 -> 256 -> 512 -> 512.
        for (wait, next_wait) in [(64, 128), (128, 256), (256, 512), (512, 512)] {
            for i in 0..wait {
                assert_eq!(g.state(), GateState::Plain, "plain tick {i}/{wait}");
                g.record_plain(10.0);
            }
            assert_eq!(g.state(), GateState::Trial);
            assert!(g.should_draft());
            // Trial fails (12 ms/tok > 10.5 ms/tok).
            for _ in 0..GATE_WINDOW {
                g.record_round(12.0, 1);
            }
            assert_eq!(g.state(), GateState::Plain);
            assert_eq!(g.retrial_after(), next_wait);
        }

        // Next trial succeeds (8 ms/tok <= 10.5 ms/tok) -> back to Rounds and resets retrial to 64.
        for _ in 0..512 {
            g.record_plain(10.0);
        }
        assert_eq!(g.state(), GateState::Trial);
        for _ in 0..GATE_WINDOW {
            g.record_round(24.0, 3);
        }
        assert_eq!(g.state(), GateState::Rounds);
        assert_eq!(g.retrial_after(), 64);
    }

    #[test]
    fn reprobes_every_512_tokens_while_in_rounds() {
        let mut g = Gate::default();
        // Establish plain baseline of 15 ms/tok.
        for _ in 0..GATE_WINDOW {
            g.record_round(30.0, 3);
        }
        g.record_plain(50.0);
        g.record_plain(15.0);
        g.record_plain(15.0);
        assert_eq!(g.state(), GateState::Rounds);

        // Emit 510 tokens (170 rounds × 3) -> still Rounds.
        for _ in 0..170 {
            g.record_round(30.0, 3);
        }
        assert_eq!(g.state(), GateState::Rounds);
        // One more round crosses 512 -> Probe.
        g.record_round(30.0, 3);
        assert_eq!(g.state(), GateState::Probe);
    }

    #[test]
    fn five_percent_margin_keeps_drafting_on_tie() {
        let mut g = Gate::default();
        for _ in 0..GATE_WINDOW {
            g.record_round(10.4, 1);
        }
        g.record_plain(50.0);
        g.record_plain(10.0);
        g.record_plain(10.0);
        // 10.4 <= 10.0 * 1.05 -> stays in Rounds.
        assert_eq!(g.state(), GateState::Rounds);

        // Now 10.6 > 10.5 -> drops to Plain after 8 rounds.
        for _ in 0..GATE_WINDOW {
            g.record_round(10.6, 1);
        }
        assert_eq!(g.state(), GateState::Plain);
    }

    #[test]
    fn single_wall_ms_outlier_spike_does_not_trip_gate() {
        let mut g = Gate::new(GateConfig::inkling_default());
        // Establish plain baseline of 24.4 ms/tok after initial 16-round stint at 55 ms / 3.5 tok.
        for _ in 0..GATE_INKLING_WINDOW {
            g.record_round(55.0, 4);
        }
        assert_eq!(g.state(), GateState::Probe);
        g.record_plain(120.0); // unpriced
        g.record_plain(24.4);
        g.record_plain(24.4);
        assert_eq!(g.state(), GateState::Rounds);

        // First round of the new stint hits a 1,500 ms OS preemption spike; clamped to 8× plain.
        g.record_round(1500.0, 3);
        for _ in 1..GATE_INKLING_WINDOW {
            g.record_round(55.0, 3);
        }
        assert_eq!(
            g.state(),
            GateState::Rounds,
            "early-stint spike must not falsely trip gate"
        );

        // Mid-stint 1,500 ms spike after EMA is established; clamped to 2.5× round EMA.
        g.record_round(1500.0, 3);
        for _ in 0..GATE_INKLING_WINDOW {
            g.record_round(55.0, 3);
        }
        assert_eq!(
            g.state(),
            GateState::Rounds,
            "mid-stint spike must not falsely trip gate"
        );
    }

    #[test]
    fn inkling_default_survives_brief_prose_dip_and_caps_retrial_at_128() {
        let mut g = Gate::new(GateConfig::inkling_default());
        for _ in 0..GATE_INKLING_WINDOW {
            g.record_round(55.0, 4);
        }
        g.record_plain(80.0); // unpriced
        g.record_plain(24.4);
        g.record_plain(24.4);
        assert_eq!(g.state(), GateState::Rounds);

        // Brief 8-round creative prose dip to 2.0 tok/rd inside a 3.5+ tok/rd stint: must stay on.
        for _ in 0..8 {
            g.record_round(55.0, 4);
        }
        for _ in 0..8 {
            g.record_round(55.0, 2);
        }
        assert_eq!(
            g.state(),
            GateState::Rounds,
            "8-round prose dip inside a healthy stint must not trip gate"
        );

        // Genuine collapse (55 ms / 1 tok = 55 ms/tok >> 24.4 * 1.15 = 28.06) trips cleanly.
        for _ in 0..GATE_INKLING_WINDOW * 2 {
            if g.state() == GateState::Plain {
                break;
            }
            g.record_round(55.0, 1);
        }
        assert_eq!(g.state(), GateState::Plain);
        assert_eq!(g.retrial_after(), 32);

        // Failed trials back off 32 -> 64 -> 128 -> 128 (capped at 128, not 512).
        for (wait, next_wait) in [(32, 64), (64, 128), (128, 128)] {
            for i in 0..wait {
                assert_eq!(g.state(), GateState::Plain, "plain tick {i}/{wait}");
                g.record_plain(24.4);
            }
            assert_eq!(g.state(), GateState::Trial);
            for _ in 0..GATE_INKLING_WINDOW {
                g.record_round(55.0, 1);
            }
            assert_eq!(g.state(), GateState::Plain);
            assert_eq!(g.retrial_after(), next_wait);
        }
    }
}
