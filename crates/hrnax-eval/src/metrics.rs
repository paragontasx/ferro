//! Agreement metrics: top-1 agreement, mean KL divergence `KL(softmax(reference) ‖ softmax(ours))`
//! in f64 nats, reference top-1 inside our top-k, first-position split (pure prefill row vs decode
//! rows), non-finite detection, relative RMS, and BF16-step counting at row scale
//! `max(|value|, row RMS)`.

use serde::{Deserialize, Serialize};

/// Widens a BF16 bit pattern to f32 exactly (sign, exponent and mantissa are the top 16 bits of an
/// f32; every BF16 value widens losslessly).
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// A BF16 bit pattern is non-finite when its exponent bits are all ones (inf or NaN).
pub fn bf16_bits_nonfinite(bits: u16) -> bool {
    bits & 0x7f80 == 0x7f80
}

pub fn any_nonfinite_f32(values: &[f32]) -> bool {
    values.iter().any(|v| !v.is_finite())
}

/// The argmax of a logits row, ties going to the lowest id.
pub fn argmax(row: &[f32]) -> usize {
    if row.is_empty() {
        return 0;
    }
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Log-softmax over a finite logits row in f64, max-shifted so no exp overflows and no tail entry
/// underflows to `-inf` (unlike `exp(x).ln()`, which produces `-inf` once `x - max < -745`).
fn log_softmax_f64(row: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let max = row
        .iter()
        .fold(f32::NEG_INFINITY, |a, &v| if v > a { v } else { a });
    let max_f = f64::from(max);
    let shifted: Vec<f64> = row.iter().map(|&v| f64::from(v) - max_f).collect();
    let exps: Vec<f64> = shifted.iter().map(|&d| d.exp()).collect();
    let sum: f64 = exps.iter().sum();
    let log_sum = sum.ln();
    let probs: Vec<f64> = exps.into_iter().map(|e| e / sum).collect();
    let log_probs: Vec<f64> = shifted.into_iter().map(|d| d - log_sum).collect();
    (probs, log_probs)
}

/// `KL(softmax(reference) ‖ softmax(ours))` in nats computed in log-space so finite tail logits
/// never underflow `q_i` to 0 and return spurious infinity.
fn kl_logits_f64(reference: &[f32], ours: &[f32]) -> f64 {
    let (p, log_p) = log_softmax_f64(reference);
    let (_, log_q) = log_softmax_f64(ours);
    let mut kl = 0.0;
    for ((&pi, &lpi), &lqi) in p.iter().zip(&log_p).zip(&log_q) {
        if pi > 0.0 {
            kl += pi * (lpi - lqi);
        }
    }
    kl.max(0.0)
}

/// `KL(p ‖ q)` in nats for probabilities `p` and `q`: `Σ pᵢ ln(pᵢ/qᵢ)`, with the `pᵢ = 0` terms
/// contributing 0 (`0 ln 0 = 0`) and a `qᵢ = 0` under a `pᵢ > 0` giving infinity.
pub fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    let mut kl = 0.0;
    for (&pi, &qi) in p.iter().zip(q) {
        if pi > 0.0 {
            if qi <= 0.0 {
                return f64::INFINITY;
            }
            kl += pi * (pi.ln() - qi.ln());
        }
    }
    kl
}

/// Our top-`k` ids of a logits row: value descending, ties to the lowest id.
pub fn top_k_ids(row: &[f32], k: usize) -> Vec<usize> {
    let mut best: Vec<(f32, usize)> = Vec::with_capacity(k);
    for (i, &v) in row.iter().enumerate() {
        let slot = best
            .iter()
            .position(|&(bv, bi)| v > bv || (v == bv && i < bi));
        match slot {
            Some(at) if at < k => best.insert(at, (v, i)),
            None if best.len() < k => best.push((v, i)),
            _ => {}
        }
        if best.len() > k {
            best.truncate(k);
        }
    }
    best.into_iter().map(|(_, i)| i).collect()
}

/// One compared position.
#[derive(Debug, Clone, PartialEq)]
pub struct RowVerdict {
    /// Our argmax equals the reference's. A position with any non-finite logit counts as a miss.
    pub top1_agrees: bool,
    /// Reference top-1 id is inside our top-k. Same rule for non-finite rows.
    pub ref_top1_in_our_top_k: bool,
    /// KL divergence in nats, `None` when a non-finite logit made the mean meaningless.
    pub kl: Option<f64>,
    /// Some logit on either side is non-finite at this position.
    pub nonfinite: bool,
    /// How many logit elements are non-finite (0 for a finite row).
    pub nonfinite_logits: u64,
}

/// Compares one position: reference row against ours, `top_k` = 5 for top-5 agreement.
pub fn compare_row(reference: &[f32], ours: &[f32], top_k: usize) -> RowVerdict {
    assert_eq!(
        reference.len(),
        ours.len(),
        "compare_row: logits width mismatch ({} vs {})",
        reference.len(),
        ours.len()
    );
    let bad = any_nonfinite_f32(reference) || any_nonfinite_f32(ours);
    let nonfinite_logits = reference
        .iter()
        .chain(ours)
        .filter(|v| !v.is_finite())
        .count() as u64;
    if bad {
        return RowVerdict {
            top1_agrees: false,
            ref_top1_in_our_top_k: false,
            kl: None,
            nonfinite: true,
            nonfinite_logits,
        };
    }
    let ref_top1 = argmax(reference);
    let top1_agrees = ref_top1 == argmax(ours);
    let ref_top1_in_our_top_k = top_k_ids(ours, top_k).contains(&ref_top1);
    let kl = kl_logits_f64(reference, ours);
    RowVerdict {
        top1_agrees,
        ref_top1_in_our_top_k,
        kl: Some(kl),
        nonfinite: false,
        nonfinite_logits,
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Counters {
    pub positions: u64,
    pub top1_agree: u64,
    pub top1_in_top_k: u64,
    /// Positions with any non-finite logit.
    pub nonfinite: u64,
    /// Non-finite logit elements over those positions.
    pub nonfinite_logits: u64,
    /// The sum of the finite positions' KLDs; the mean divides by `kl_positions`.
    pub kl_sum: f64,
    pub kl_positions: u64,
}

impl Counters {
    pub fn add(&mut self, v: &RowVerdict) {
        self.positions += 1;
        self.top1_agree += u64::from(v.top1_agrees);
        self.top1_in_top_k += u64::from(v.ref_top1_in_our_top_k);
        self.nonfinite += u64::from(v.nonfinite);
        self.nonfinite_logits += v.nonfinite_logits;
        if let Some(kl) = v.kl {
            self.kl_sum += kl;
            self.kl_positions += 1;
        }
    }

    pub fn merge(&mut self, other: &Counters) {
        self.positions += other.positions;
        self.top1_agree += other.top1_agree;
        self.top1_in_top_k += other.top1_in_top_k;
        self.nonfinite += other.nonfinite;
        self.nonfinite_logits += other.nonfinite_logits;
        self.kl_sum += other.kl_sum;
        self.kl_positions += other.kl_positions;
    }

    pub fn top1_share(&self) -> f64 {
        share(self.top1_agree, self.positions)
    }

    pub fn top1_in_top_k_share(&self) -> f64 {
        share(self.top1_in_top_k, self.positions)
    }

    /// Mean KL divergence in nats over comparable (finite) positions.
    pub fn mean_kl(&self) -> f64 {
        if self.kl_positions == 0 {
            0.0
        } else {
            self.kl_sum / self.kl_positions as f64
        }
    }
}

fn share(part: u64, total: u64) -> f64 {
    if total == 0 {
        0.0
    } else {
        part as f64 / total as f64
    }
}

/// One prompt's aggregate, after [`Aggregator::end_prompt`].
#[derive(Debug, Clone, PartialEq)]
pub struct PromptVerdict {
    pub name: String,
    pub counters: Counters,
    /// Reference top-1 inside our top-k at the first (pure prefill) position; `None` when empty.
    pub first_position_in_top_k: Option<bool>,
}

/// The running aggregate over prompts of a capture run.
#[derive(Debug)]
pub struct Aggregator {
    top_k: usize,
    prompts: Vec<PromptVerdict>,
    current: Option<Current>,
    total: Counters,
    first_position: Counters,
    decode: Counters,
}

#[derive(Debug)]
struct Current {
    name: String,
    counters: Counters,
    rows: u64,
    first_in_top_k: Option<bool>,
}

impl Aggregator {
    pub fn new(top_k: usize) -> Aggregator {
        Aggregator {
            top_k,
            prompts: Vec::new(),
            current: None,
            total: Counters::default(),
            first_position: Counters::default(),
            decode: Counters::default(),
        }
    }

    /// Starts a prompt's row run. Row 0 is the pure-prefill position and rows 1.. are decode rows.
    pub fn begin_prompt(&mut self, name: &str) {
        assert!(
            self.current.is_none(),
            "begin_prompt while prompt {:?} is still open",
            self.current.as_ref().map(|c| c.name.as_str())
        );
        self.current = Some(Current {
            name: name.to_owned(),
            counters: Counters::default(),
            rows: 0,
            first_in_top_k: None,
        });
    }

    pub fn add_row(&mut self, reference: &[f32], ours: &[f32]) -> RowVerdict {
        let verdict = compare_row(reference, ours, self.top_k);
        let current = self.current.as_mut().expect("add_row before begin_prompt");
        current.counters.add(&verdict);
        if current.rows == 0 {
            self.first_position.add(&verdict);
            current.first_in_top_k = Some(verdict.ref_top1_in_our_top_k);
        } else {
            self.decode.add(&verdict);
        }
        self.total.add(&verdict);
        current.rows += 1;
        verdict
    }

    /// Closes the prompt: its aggregate becomes available in [`Aggregator::prompts`].
    pub fn end_prompt(&mut self) {
        if let Some(current) = self.current.take() {
            self.prompts.push(PromptVerdict {
                name: current.name,
                counters: current.counters,
                first_position_in_top_k: current.first_in_top_k,
            });
        }
    }

    pub fn totals(&self) -> &Counters {
        &self.total
    }

    pub fn first_position_totals(&self) -> &Counters {
        &self.first_position
    }

    pub fn decode_totals(&self) -> &Counters {
        &self.decode
    }

    pub fn prompts(&self) -> &[PromptVerdict] {
        &self.prompts
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Bars {
    pub top1_overall: f64,
    pub top1_prompt: f64,
    pub kld_overall: f64,
    pub kld_prompt: f64,
    pub top_k_overall: f64,
    pub top_k_prompt: f64,
}

/// Default whole-model agreement bars.
pub const AGREE_BARS: Bars = Bars {
    top1_overall: 0.96,
    top1_prompt: 0.92,
    kld_overall: 0.020,
    kld_prompt: 0.045,
    top_k_overall: 0.99,
    top_k_prompt: 0.97,
};

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("{0}")]
pub struct ShapeError(pub String);

/// `RMS(values)` in f64.
pub fn rms(values: &[f32]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let sum: f64 = values
        .iter()
        .map(|v| {
            let v = f64::from(*v);
            v * v
        })
        .sum();
    (sum / values.len() as f64).sqrt()
}

/// Relative RMS of `ours` against `reference` in f64: `RMS(ours − reference) / RMS(reference)`.
pub fn relative_rms(ours: &[f32], reference: &[f32]) -> Result<f64, ShapeError> {
    if ours.len() != reference.len() {
        return Err(ShapeError(format!(
            "relative RMS: {} values against {}",
            ours.len(),
            reference.len()
        )));
    }
    let diff: Vec<f32> = ours.iter().zip(reference).map(|(o, s)| o - s).collect();
    let numer = rms(&diff);
    let denom = rms(reference);
    if denom == 0.0 {
        Ok(if numer == 0.0 { 0.0 } else { f64::INFINITY })
    } else {
        Ok(numer / denom)
    }
}

/// BF16 step census at row scale `max(|ours|, |reference|, row RMS)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepCensus {
    pub elements: u64,
    pub max_steps: f64,
    pub max_own_steps: i64,
    pub differing: u64,
    pub within_2: u64,
}

impl StepCensus {
    pub fn differing_share(&self) -> f64 {
        share(self.differing, self.elements)
    }

    pub fn within_2_share(&self) -> f64 {
        share(self.within_2, self.elements)
    }

    pub fn within_2_pct(&self) -> f64 {
        100.0 * self.within_2_share()
    }
}

fn bf16_ordered(bits: u16) -> i32 {
    if bits & 0x8000 != 0 {
        -i32::from(bits & 0x7fff)
    } else {
        i32::from(bits)
    }
}

/// BF16 step census of `ours` against `reference` in row-major order with `cols` values per row.
pub fn bf16_steps_at_row_scale(
    ours: &[u16],
    reference: &[u16],
    cols: usize,
) -> Result<StepCensus, ShapeError> {
    if ours.len() != reference.len() {
        return Err(ShapeError(format!(
            "row-scale steps: {} values against {}",
            ours.len(),
            reference.len()
        )));
    }
    if cols == 0 || !ours.len().is_multiple_of(cols) {
        return Err(ShapeError(format!(
            "row-scale steps: {} values do not divide into rows of {cols}",
            ours.len()
        )));
    }
    let mut census = StepCensus {
        elements: ours.len() as u64,
        max_steps: 0.0,
        max_own_steps: 0,
        differing: 0,
        within_2: 0,
    };
    for row_start in (0..ours.len()).step_by(cols) {
        let s_row = &reference[row_start..row_start + cols];
        let o_row = &ours[row_start..row_start + cols];
        let rms = (s_row
            .iter()
            .map(|&b| {
                let v = f64::from(bf16_bits_to_f32(b));
                v * v
            })
            .sum::<f64>()
            / cols as f64)
            .sqrt();
        for i in 0..cols {
            let s = bf16_bits_to_f32(s_row[i]);
            let o = bf16_bits_to_f32(o_row[i]);
            let scale = f64::from(o.abs().max(s.abs())).max(rms);
            let steps = if scale == 0.0 {
                0.0
            } else {
                let ulp = f64::powi(2.0, scale.log2().floor() as i32 - 7);
                f64::from((o - s).abs()) / ulp
            };
            let own = i64::from(bf16_ordered(o_row[i]) - bf16_ordered(s_row[i])).abs();
            census.max_own_steps = census.max_own_steps.max(own);
            census.max_steps = census.max_steps.max(steps);
            if o_row[i] != s_row[i] {
                census.differing += 1;
            }
            if steps <= 2.0 {
                census.within_2 += 1;
            }
        }
    }
    Ok(census)
}
