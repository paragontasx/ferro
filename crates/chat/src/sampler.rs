//! Deterministic host sampler and plain-greedy rule.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{Params, RawTokenLogprob};

/// Full-vocabulary online log-sum-exp statistics emitted alongside GPU top-K (`12 B/row`).
///
/// Computed over all finite logits `x_j` in `0..n` (skipping `NaN` and `-inf`):
/// - `max_logit = max_j x_j`
/// - `sum_exp_t1 = Σ_j exp(x_j - max_logit)` (`T_0 = 1.0`)
/// - `sum_exp_t2 = Σ_j exp((x_j - max_logit) * 0.5)` (`T_0 = 2.0`)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VocabTailStats {
    pub max_logit: f32,
    pub sum_exp_t1: f32,
    pub sum_exp_t2: f32,
}

/// Outcome of Sun et al. (ICLR 2025) provably exact Block Verification along a primary draft
/// chain of length `gamma = draft_ids.len()`.
#[derive(Clone, Debug, PartialEq)]
pub enum BlockVerifyResult {
    /// All `gamma` draft tokens `(x_1..x_gamma)` were accepted (`tau == gamma`). The caller should
    /// sample the bonus token from the target distribution at the chain leaf `p[gamma + 1]`.
    AcceptAll,
    /// Accepted prefix length `tau < gamma` (`x_1..x_tau`, where `tau` may be `0`), paired with
    /// the exact normalized recovery distribution `residual` (`Σ p = 1.0`) at position `tau + 1`
    /// after rejecting the primary child `x_{tau + 1}` and all longer suffixes.
    AcceptPrefix {
        accepted: usize,
        residual: Vec<(u32, f64)>,
    },
}

/// O(1) lookup table for masked special token IDs.
///
/// Uses an inline 256-bit mask when `max - min < 256` (covering 100% of Qwen4 and Inkling 2
/// special-token blocks) and a range-guarded sorted binary search otherwise.
#[derive(Clone, Debug)]
struct MaskedLookup {
    sorted: Vec<u32>,
    min: u32,
    max: u32,
    bits: [u64; 4],
    use_bits: bool,
}

impl MaskedLookup {
    fn new(ids: &[u32]) -> Self {
        if ids.is_empty() {
            return Self {
                sorted: Vec::new(),
                min: u32::MAX,
                max: 0,
                bits: [0; 4],
                use_bits: false,
            };
        }
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let min = sorted[0];
        let max = *sorted.last().expect("non-empty");
        let use_bits = (max - min) < 256;
        let mut bits = [0u64; 4];
        if use_bits {
            for &id in &sorted {
                let off = (id - min) as usize;
                bits[off >> 6] |= 1u64 << (off & 63);
            }
        }
        Self {
            sorted,
            min,
            max,
            bits,
            use_bits,
        }
    }

    #[inline(always)]
    fn contains(&self, id: u32) -> bool {
        if id < self.min || id > self.max {
            return false;
        }
        if self.use_bits {
            let off = (id - self.min) as usize;
            (self.bits[off >> 6] & (1u64 << (off & 63))) != 0
        } else {
            self.sorted.binary_search(&id).is_ok()
        }
    }
}

/// Pure deterministic host sampler (§9.1–§9.2, E4-D9, E4-D10).
#[derive(Clone, Debug)]
pub struct Sampler {
    params: Params,
    seed_root: u64,
    defined_vocab: u32,
    masked_ids: Vec<u32>,
    masked: MaskedLookup,
    lossless_spec: bool,
}

impl Sampler {
    /// Construct a sampler for a single request.
    ///
    /// Defaults to `lossless_spec = false` so seeded requests and direct unit/exactness tests stay
    /// 0-ULP seed-exact (`EI-D8`). Call [`Self::with_lossless_spec`] for unseeded stochastic
    /// requests that want exact lossless speculative rejection sampling.
    pub fn new(params: Params, seed_root: u64, defined_vocab: u32, masked_ids: Vec<u32>) -> Self {
        let masked = MaskedLookup::new(&masked_ids);
        Self {
            params,
            seed_root,
            defined_vocab,
            masked_ids,
            masked,
            lossless_spec: false,
        }
    }

    /// Enable or disable lossless speculative rejection sampling (`min(1, p/q)` + residual
    /// resample). Must remain `false` whenever the caller supplied an explicit `seed` (`EI-D8`).
    pub fn with_lossless_spec(mut self, enabled: bool) -> Self {
        self.lossless_spec = enabled;
        self
    }

    /// True when speculative tree verification should use exact lossless rejection sampling
    /// instead of fixed-RNG CDF coupling.
    pub fn use_lossless_spec(&self) -> bool {
        self.lossless_spec
            && self.params.temperature > 0.0
            && self.params.top_k != 1
            && self.params.top_p > 0.0
    }

    /// True iff this request takes E3's plain GPU argmax path (§9.1, E4-D9).
    pub fn is_plain_greedy(&self) -> bool {
        self.params.plain_greedy()
    }

    /// Sampling parameters.
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// Seed root used by `uniform(seed_root, pos)`.
    pub fn seed_root(&self) -> u64 {
        self.seed_root
    }

    /// Number of defined vocabulary ids (`0..defined_vocab`).
    pub fn defined_vocab(&self) -> u32 {
        self.defined_vocab
    }

    /// Special token ids masked to `-inf` on the host path.
    pub fn masked_ids(&self) -> &[u32] {
        &self.masked_ids
    }

    fn has_score_mods(&self, prior: &[u32]) -> bool {
        let rep_active =
            self.params.repetition_penalty != 0.0 && self.params.repetition_penalty != 1.0;
        let pres_active = self.params.presence_penalty != 0.0;
        let freq_active = self.params.frequency_penalty != 0.0;
        !self.params.logit_bias.is_empty()
            || ((rep_active || pres_active || freq_active) && !prior.is_empty())
    }

    fn is_greedy_mode(&self) -> bool {
        self.params.temperature == 0.0 || self.params.top_k == 1 || self.params.top_p == 0.0
    }

    fn apply_score_mods(&self, prior: &[u32], logits: &[f32], vocab_end: usize) -> Vec<f32> {
        let mut scores = logits[..vocab_end].to_vec();

        // Step 1: logit_bias
        for &(id, bias) in &self.params.logit_bias {
            if let Some(slot) = scores.get_mut(id as usize) {
                *slot += bias;
            }
        }

        // Step 2: penalties over `prior` (repetition, presence, frequency)
        let rep_active =
            self.params.repetition_penalty != 0.0 && self.params.repetition_penalty != 1.0;
        let pres_active = self.params.presence_penalty != 0.0;
        let freq_active = self.params.frequency_penalty != 0.0;

        if (rep_active || pres_active || freq_active) && !prior.is_empty() {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &id in prior {
                if (id as usize) < scores.len() {
                    *counts.entry(id).or_insert(0) += 1;
                }
            }
            for (id, count) in counts {
                let s = &mut scores[id as usize];
                if rep_active {
                    let r = self.params.repetition_penalty;
                    if *s > 0.0 {
                        *s /= r;
                    } else {
                        *s *= r;
                    }
                }
                if pres_active {
                    *s -= self.params.presence_penalty;
                }
                if freq_active {
                    *s -= self.params.frequency_penalty * (count as f32);
                }
            }
        }
        scores
    }

    /// Choose the next token id purely from `(pos, prior, logits)` following §9.2 steps 1–7.
    pub fn choose_from_logits(&self, pos: u64, prior: &[u32], logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let vocab_end = (self.defined_vocab as usize).min(logits.len());
        let modified: Option<Vec<f32>> = self
            .has_score_mods(prior)
            .then(|| self.apply_score_mods(prior, logits, vocab_end));
        let scores: &[f32] = modified.as_deref().unwrap_or(&logits[..vocab_end]);

        // Step 4: greedy (temperature == 0.0 || top_k == 1 || top_p == 0.0) -> argmax, lowest id on ties
        if self.is_greedy_mode() {
            return argmax_lowest_id_fast(scores, vocab_end, &self.masked);
        }

        // Fast exact single-pass O(V) bounded-heap selection for `top_k > 0` (`2 <= k <= 1024`):
        // avoids allocating and partitioning a full `V`-element `Vec<(u32, f64)>` while remaining
        // 0-ULP bit-identical to `choose_from_candidates` (including exact tie-breaking, `-0.0`,
        // `NaN`, `±inf`, and masked IDs).
        let top_k = self.params.top_k as usize;
        if top_k > 0
            && top_k <= TOP_K_FAST_MAX
            && top_k < vocab_end
            && (1e-5..1e5).contains(&self.params.temperature)
        {
            let temp = self.params.temperature as f64;
            let top = select_top_k_f32(scores, vocab_end, top_k, &self.masked);
            let candidates: Vec<(u32, f64)> = top
                .into_iter()
                .map(|(id, s)| (id, (s as f64) / temp))
                .collect();
            return self.choose_from_candidates(pos, candidates, vocab_end);
        }

        // Fast exact path for `top_k == 0` on large vocabularies: avoids allocating and sorting all
        // 200K+ vocabulary rows while guaranteeing exact coverage of `top_p` / `min_p` / `u`.
        if self.params.top_k == 0
            && let Some(id) = self.try_choose_top_k_zero_fast(pos, scores, vocab_end)
        {
            return id;
        }

        // General path: collect valid unmasked scaled scores, truncate to top_k, sort, softmax.
        let temp = self.params.temperature as f64;
        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(scores.len());
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || self.masked.contains(id) {
                continue;
            }
            candidates.push((id, (s as f64) / temp));
        }

        self.choose_from_candidates(pos, candidates, vocab_end)
    }

    /// Exact fast path for `top_k == 0` over host `scores[..vocab_end]`, avoiding O(V log V) sort
    /// across the full vocabulary. Uses a zero-`exp` binned tail upper bound when `top_p < 1.0` or
    /// `min_p > 0.0` proves the exact support cutoff, falling back to an exact `exp` tail scan on
    /// rare boundary rows.
    fn try_choose_top_k_zero_fast(
        &self,
        pos: u64,
        scores: &[f32],
        vocab_end: usize,
    ) -> Option<u32> {
        let temp = self.params.temperature as f64;
        if !(1e-5..1e5).contains(&self.params.temperature) {
            return None;
        }

        // Pass 1: find maximum unmasked finite `s` via chunked f32 scan (bails on unmasked `+inf`).
        let max_f32 = match find_max_unmasked_f32(scores, vocab_end, &self.masked) {
            MaxUnmasked::NoneValid => {
                return Some(first_unmasked_id_fast(vocab_end, &self.masked));
            }
            MaxUnmasked::HasPosInf => return None,
            MaxUnmasked::Finite(v) => v,
        };
        let max_s = (max_f32 as f64) / temp;

        // Fast binned zero-exp tail pass when `top_p < 1.0 || min_p > 0.0` (Step 7 renormalizes
        // the kept prefix so exact `sum_w` cancels once `keep` is provably invariant).
        if (self.params.top_p < 1.0 || self.params.min_p > 0.0)
            && let Some(probs) =
                self.try_top_k_zero_binned_dist(scores, vocab_end, max_f32, max_s, temp)
        {
            if probs.len() == 1 {
                return Some(probs[0].0);
            }
            let u = uniform(self.seed_root, pos);
            let mut cum = 0.0_f64;
            let mut boundary_safe = true;
            for (i, &(id, p)) in probs.iter().enumerate() {
                cum += p;
                if i + 1 < probs.len() && (cum - u).abs() <= 1e-11 {
                    boundary_safe = false;
                    break;
                }
                if cum > u {
                    return Some(id);
                }
            }
            if boundary_safe {
                return Some(probs.last().map(|&(id, _)| id).unwrap_or(0));
            }
        }

        // Exact `exp` tail pass (handles pure temperature `top_p == 1.0 && min_p == 0.0` and rare
        // boundary rows where the binned tail interval straddled `top_p` or `u`).
        const HEAD_CUTOFF: f64 = 14.0;
        const TAIL_CUTOFF: f64 = 45.0;
        let head_thresh = max_s - HEAD_CUTOFF;
        let tail_thresh = max_s - TAIL_CUTOFF;

        let mut head: Vec<(u32, f64, f64)> = Vec::with_capacity(256);
        let mut tail_w = 0.0_f64;
        for (i, &s) in scores.iter().take(vocab_end).enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || self.masked.contains(id) {
                continue;
            }
            let scaled = (s as f64) / temp;
            if scaled >= head_thresh {
                head.push((id, scaled, (scaled - max_s).exp()));
            } else if scaled >= tail_thresh {
                tail_w += (scaled - max_s).exp();
            }
        }

        head.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Sum head weights in descending order, then add tail_w.
        let mut head_w = 0.0_f64;
        for &(_, _, w) in &head {
            head_w += w;
        }
        let sum_w = head_w + tail_w;
        if !(sum_w > 0.0 && sum_w.is_finite()) {
            return None;
        }

        // Determine if `head` strictly covers the post-filter support (or `u` for pure top_p=1).
        let mut probs: Vec<(u32, f64)> = head.iter().map(|&(id, _, w)| (id, w / sum_w)).collect();
        let mut head_sufficient = false;

        if self.params.top_p < 1.0 {
            let top_p = self.params.top_p as f64;
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for (i, &(_, p)) in probs.iter().enumerate() {
                if i == 0 || cum < top_p {
                    keep = i + 1;
                    cum += p;
                } else {
                    break;
                }
            }
            if cum >= top_p {
                probs.truncate(keep);
                head_sufficient = true;
            }
        }

        if self.params.min_p > 0.0 {
            let min_p = self.params.min_p as f64;
            if !head_sufficient {
                // Any omitted token has `w < exp(-HEAD_CUTOFF)` whereas `w_0 = 1.0`.
                if (-HEAD_CUTOFF).exp() < min_p * (1.0 - 1e-9) {
                    head_sufficient = true;
                }
            }
            if head_sufficient {
                let threshold = min_p * probs[0].1;
                let mut keep = 1usize;
                for (i, &(_, p)) in probs.iter().enumerate().skip(1) {
                    if p >= threshold {
                        keep = i + 1;
                    } else {
                        break;
                    }
                }
                probs.truncate(keep);
            }
        }

        let u = uniform(self.seed_root, pos);
        if head_sufficient {
            let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
            let mut cum = 0.0_f64;
            for &(id, p) in &probs {
                cum += p / kept_sum;
                if cum > u {
                    return Some(id);
                }
            }
            return Some(probs.last().map(|&(id, _)| id).unwrap_or(0));
        }

        // Pure temperature (`top_p == 1.0 && min_p == 0.0`): if `u` falls strictly inside `head`,
        // we still avoid sorting the remaining 200K tail tokens.
        if self.params.top_p >= 1.0 && self.params.min_p == 0.0 && (head_w / sum_w) > u + 1e-12 {
            let mut cum = 0.0_f64;
            for &(id, p) in &probs {
                cum += p;
                if cum > u {
                    return Some(id);
                }
            }
        }

        None
    }

    /// Fast zero-`exp` binned tail upper-bound pass for `top_k == 0` with `top_p < 1.0` or
    /// `min_p > 0.0`. Returns `Some(normalized_probs)` **only** when the kept prefix is provably
    /// invariant across all `sum_w ∈ [sum_lo, sum_hi]`.
    fn try_top_k_zero_binned_dist(
        &self,
        scores: &[f32],
        vocab_end: usize,
        max_f32: f32,
        max_s: f64,
        temp: f64,
    ) -> Option<Vec<(u32, f64)>> {
        const HEAD_CUTOFF: f64 = 12.0;
        const TAIL_CUTOFF: f64 = 45.0;
        const BIN_WIDTH: f64 = 0.25;
        const BIN_COUNT: usize = 132; // covers [12.0, 45.0) nats in 0.25-nat steps
        const OVERFLOW_BIN: usize = BIN_COUNT; // >= 45.0 nats (exp(-45) < 3e-20)
        const BIN_SAFETY_NATS: f64 = 0.02;

        if max_f32.abs() > 1e4 || max_s.abs() > 1e4 {
            return None;
        }
        let head_thresh = max_s - HEAD_CUTOFF;
        // Conservative `f32` guard strictly below `(max_s - HEAD_CUTOFF) * temp` so no token with
        // `scaled >= head_thresh` can ever be missed.
        let head_thresh_f32 = ((max_s - (HEAD_CUTOFF + 0.02)) * temp) as f32;
        if !head_thresh_f32.is_finite()
            || head_thresh_f32 >= max_f32
            || ((head_thresh_f32 as f64) / temp) > head_thresh
        {
            return None;
        }

        let inv_temp_f32 = (1.0_f64 / temp) as f32;
        if !inv_temp_f32.is_finite() || inv_temp_f32 <= 0.0 {
            return None;
        }
        let scale_to_bin = (1.0 / BIN_WIDTH) as f32 * inv_temp_f32;
        if !scale_to_bin.is_finite() || scale_to_bin <= 0.0 {
            return None;
        }
        let tail_thresh_f32 = ((max_s - (TAIL_CUTOFF + 0.05)) * temp) as f32;
        let head_cutoff_bins = (HEAD_CUTOFF / BIN_WIDTH) as f32;

        let slice = &scores[..vocab_end];
        let mut head: Vec<(u32, f64, f64)> = Vec::with_capacity(256);
        let mut sliver_w = 0.0_f64;
        let mut bin_counts = [0u32; BIN_COUNT + 1];
        let max_bin_idx = (BIN_COUNT - 1) as f32;

        // Per-element 0.25-nat binning (avoids chunk-max blowup while keeping zero `exp()` calls
        // on the entire tail; 16-wide chunk guard skips chunks entirely below `tail_thresh_f32`).
        let (chunks, rem) = slice.as_chunks::<16>();
        let mut base = 0usize;
        for chunk in chunks {
            let any_above_tail = (chunk[0] >= tail_thresh_f32)
                | (chunk[1] >= tail_thresh_f32)
                | (chunk[2] >= tail_thresh_f32)
                | (chunk[3] >= tail_thresh_f32)
                | (chunk[4] >= tail_thresh_f32)
                | (chunk[5] >= tail_thresh_f32)
                | (chunk[6] >= tail_thresh_f32)
                | (chunk[7] >= tail_thresh_f32)
                | (chunk[8] >= tail_thresh_f32)
                | (chunk[9] >= tail_thresh_f32)
                | (chunk[10] >= tail_thresh_f32)
                | (chunk[11] >= tail_thresh_f32)
                | (chunk[12] >= tail_thresh_f32)
                | (chunk[13] >= tail_thresh_f32)
                | (chunk[14] >= tail_thresh_f32)
                | (chunk[15] >= tail_thresh_f32);
            if !any_above_tail {
                bin_counts[OVERFLOW_BIN] = bin_counts[OVERFLOW_BIN].saturating_add(16);
                base += 16;
                continue;
            }
            let any_head = (chunk[0] >= head_thresh_f32)
                | (chunk[1] >= head_thresh_f32)
                | (chunk[2] >= head_thresh_f32)
                | (chunk[3] >= head_thresh_f32)
                | (chunk[4] >= head_thresh_f32)
                | (chunk[5] >= head_thresh_f32)
                | (chunk[6] >= head_thresh_f32)
                | (chunk[7] >= head_thresh_f32)
                | (chunk[8] >= head_thresh_f32)
                | (chunk[9] >= head_thresh_f32)
                | (chunk[10] >= head_thresh_f32)
                | (chunk[11] >= head_thresh_f32)
                | (chunk[12] >= head_thresh_f32)
                | (chunk[13] >= head_thresh_f32)
                | (chunk[14] >= head_thresh_f32)
                | (chunk[15] >= head_thresh_f32);
            if !any_head {
                // Fast tail-only chunk: every element is `< head_thresh_f32` (so no head push, no
                // `exp()`, and counting any rare masked/NaN/-inf entry into `tail_hi` only
                // widens the upper bound conservatively).
                for &s in chunk {
                    if s >= tail_thresh_f32 {
                        let b = ((max_f32 - s) * scale_to_bin - head_cutoff_bins)
                            .clamp(0.0, max_bin_idx) as usize;
                        bin_counts[b] += 1;
                    } else if s > f32::NEG_INFINITY {
                        bin_counts[OVERFLOW_BIN] += 1;
                    }
                }
            } else {
                for (j, &s) in chunk.iter().enumerate() {
                    let id = (base + j) as u32;
                    if s.is_nan() || s == f32::NEG_INFINITY || self.masked.contains(id) {
                        continue;
                    }
                    if s >= head_thresh_f32 {
                        let scaled = (s as f64) / temp;
                        if scaled >= head_thresh {
                            head.push((id, scaled, (scaled - max_s).exp()));
                        } else {
                            sliver_w += (scaled - max_s).exp();
                        }
                    } else if s >= tail_thresh_f32 {
                        let b = ((max_f32 - s) * scale_to_bin - head_cutoff_bins)
                            .clamp(0.0, max_bin_idx) as usize;
                        bin_counts[b] += 1;
                    } else {
                        bin_counts[OVERFLOW_BIN] += 1;
                    }
                }
            }
            base += 16;
        }
        for (j, &s) in rem.iter().enumerate() {
            let id = (base + j) as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || self.masked.contains(id) {
                continue;
            }
            if s >= head_thresh_f32 {
                let scaled = (s as f64) / temp;
                if scaled >= head_thresh {
                    head.push((id, scaled, (scaled - max_s).exp()));
                } else {
                    sliver_w += (scaled - max_s).exp();
                }
            } else if s >= tail_thresh_f32 {
                let b = ((max_f32 - s) * scale_to_bin - head_cutoff_bins).clamp(0.0, max_bin_idx)
                    as usize;
                bin_counts[b] += 1;
            } else {
                bin_counts[OVERFLOW_BIN] += 1;
            }
        }

        if head.is_empty() {
            return None;
        }
        head.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut head_w = 0.0_f64;
        for &(_, _, w) in &head {
            head_w += w;
        }
        let mut tail_hi = 0.0_f64;
        for (b, &cnt) in bin_counts[..BIN_COUNT].iter().enumerate() {
            if cnt > 0 {
                let gap = (HEAD_CUTOFF + (b as f64) * BIN_WIDTH - BIN_SAFETY_NATS).max(0.0);
                tail_hi += (cnt as f64) * (-gap).exp();
            }
        }
        if bin_counts[OVERFLOW_BIN] > 0 {
            tail_hi += (bin_counts[OVERFLOW_BIN] as f64) * (-(TAIL_CUTOFF - BIN_SAFETY_NATS)).exp();
        }

        let sum_lo = head_w + sliver_w;
        let sum_hi = sum_lo + tail_hi;
        if !(sum_lo > 0.0 && sum_hi.is_finite()) {
            return None;
        }

        const EPS: f64 = 1e-9;
        let mut keep: Option<usize> = None;
        if self.params.top_p < 1.0 {
            let top_p = self.params.top_p as f64;
            let mut cum_w = 0.0_f64;
            for (i, &(_, _, w)) in head.iter().enumerate() {
                if i > 0 && (cum_w / sum_lo) >= top_p - EPS {
                    break;
                }
                cum_w += w;
                if (cum_w / sum_hi) >= top_p + EPS {
                    keep = Some(i + 1);
                    break;
                }
            }
        }

        if let Some(mut k_tp) = keep {
            if self.params.min_p > 0.0 {
                let min_p = self.params.min_p as f64;
                let mut keep_mp = 1usize;
                for (i, &(_, _, w)) in head[..k_tp].iter().enumerate().skip(1) {
                    if (w - min_p).abs() <= EPS {
                        return None;
                    }
                    if w >= min_p {
                        keep_mp = i + 1;
                    } else {
                        break;
                    }
                }
                k_tp = keep_mp;
            }
            keep = Some(k_tp);
        } else if self.params.min_p > 0.0 {
            let min_p = self.params.min_p as f64;
            if (-HEAD_CUTOFF).exp() >= min_p - EPS {
                return None;
            }
            let mut keep_mp = 1usize;
            for (i, &(_, _, w)) in head.iter().enumerate().skip(1) {
                if (w - min_p).abs() <= EPS {
                    return None;
                }
                if w >= min_p {
                    keep_mp = i + 1;
                } else {
                    break;
                }
            }
            if self.params.top_p < 1.0 && keep_mp > 1 {
                let top_p = self.params.top_p as f64;
                let cum_above: f64 = head[..keep_mp - 1].iter().map(|&(_, _, w)| w).sum();
                if (cum_above / sum_lo) >= top_p - EPS {
                    return None;
                }
            }
            keep = Some(keep_mp);
        }

        let keep = keep?;
        let kept_sum: f64 = head[..keep].iter().map(|&(_, _, w)| w).sum();
        if !(kept_sum > 0.0 && kept_sum.is_finite()) {
            return None;
        }
        let probs: Vec<(u32, f64)> = head[..keep]
            .iter()
            .map(|&(id, _, w)| (id, w / kept_sum))
            .collect();
        Some(probs)
    }

    /// Extract raw `T = 1.0` model log probability for `chosen_id` plus `top_logprobs` alternatives
    /// directly from GPU top-K `(token_id, logit)` pairs (sorted descending by `(logit, -id)`) and
    /// full-vocab [`VocabTailStats`], with zero full-vocab logits readback.
    ///
    /// Returns `None` when `chosen_id` is absent from `top_pairs`, `stats` are non-finite,
    /// `top_pairs` does not cover `top_logprobs` finite defined-vocab tokens, or `top_pairs`
    /// contains finite entries beyond `defined_vocab` (caller falls back to
    /// [`Self::logprob_from_logits`]).
    pub fn try_logprob_from_topk(
        &self,
        chosen_id: u32,
        top_pairs: &[(u32, f32)],
        stats: VocabTailStats,
        top_logprobs: u8,
    ) -> Option<RawTokenLogprob> {
        if chosen_id >= self.defined_vocab || top_pairs.is_empty() {
            return None;
        }
        if !stats.max_logit.is_finite() || !stats.sum_exp_t1.is_finite() || stats.sum_exp_t1 <= 0.0
        {
            return None;
        }
        let log_z = f64::from(stats.max_logit) + f64::from(stats.sum_exp_t1).ln();
        if !log_z.is_finite() {
            return None;
        }
        // If the GPU scanned finite logits outside `0..defined_vocab`, `stats.sum_exp_t1` includes
        // out-of-vocab mass; fall back to exact host `logprob_from_logits` over `0..defined_vocab`.
        if top_pairs
            .iter()
            .any(|&(id, v)| id >= self.defined_vocab && v.is_finite())
        {
            return None;
        }

        let mut chosen_logit: Option<f32> = None;
        let k = usize::from(top_logprobs);
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k);

        let to_lp = |val: f32| -> f32 {
            let lp = (f64::from(val) - log_z).min(0.0) as f32;
            if lp == 0.0 { 0.0 } else { lp }
        };

        for &(id, val) in top_pairs {
            if val.is_finite() && val > stats.max_logit {
                return None;
            }
            if id == chosen_id {
                chosen_logit = Some(val);
            }
            if top.len() < k && id < self.defined_vocab && val.is_finite() {
                top.push((id, to_lp(val)));
            }
        }

        let chosen_val = chosen_logit?;
        if !chosen_val.is_finite() {
            return None;
        }

        let last_val = top_pairs.last().expect("non-empty checked").1;
        let exhaustive = top_pairs.len() >= self.defined_vocab as usize || !last_val.is_finite();
        if top.len() < k && !exhaustive {
            return None;
        }

        Some(RawTokenLogprob {
            id: chosen_id,
            logprob: to_lp(chosen_val),
            top_logprobs: top,
        })
    }

    /// Exact `f64` full-vocabulary `log_softmax` at `T = 1.0` over `0..defined_vocab` for
    /// `chosen_id` and the top `top_logprobs` alternatives (sorted by `(logit descending, id ascending)`).
    pub fn logprob_from_logits(
        &self,
        chosen_id: u32,
        logits: &[f32],
        top_logprobs: u8,
    ) -> RawTokenLogprob {
        let vocab_end = (self.defined_vocab as usize).min(logits.len());
        let slice = &logits[..vocab_end];

        let mut max_logit = f64::NEG_INFINITY;
        let mut any_finite = false;
        for &v in slice {
            if v.is_finite() {
                let vf = f64::from(v);
                if !any_finite || vf > max_logit {
                    max_logit = vf;
                    any_finite = true;
                }
            }
        }
        if !any_finite {
            return RawTokenLogprob {
                id: chosen_id,
                logprob: 0.0,
                top_logprobs: Vec::new(),
            };
        }

        let k = usize::from(top_logprobs);
        let mut top_raw: Vec<(u32, f32)> = Vec::with_capacity(k);
        let mut sum_exp = 0.0_f64;

        for (i, &v) in slice.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            sum_exp += (f64::from(v) - max_logit).exp();
            if k > 0 {
                let id = i as u32;
                if top_raw.len() == k {
                    let last = top_raw[k - 1];
                    if !(v > last.1 || (v == last.1 && id < last.0)) {
                        continue;
                    }
                    top_raw.pop();
                }
                let pos = top_raw
                    .iter()
                    .position(|&(tid, tv)| v > tv || (v == tv && id < tid))
                    .unwrap_or(top_raw.len());
                top_raw.insert(pos, (id, v));
            }
        }

        let log_z = max_logit + sum_exp.ln();
        let to_lp = |val: f32| -> f32 {
            let lp = (f64::from(val) - log_z).min(0.0) as f32;
            if lp == 0.0 { 0.0 } else { lp }
        };

        let chosen_val = slice
            .get(chosen_id as usize)
            .copied()
            .unwrap_or(f32::NEG_INFINITY);
        let logprob = if chosen_val.is_finite() && log_z.is_finite() {
            to_lp(chosen_val)
        } else {
            -100.0
        };
        let top = top_raw.into_iter().map(|(id, v)| (id, to_lp(v))).collect();

        RawTokenLogprob {
            id: chosen_id,
            logprob,
            top_logprobs: top,
        }
    }

    /// Exact fast path over precomputed GPU top-K `(token_id, logit)` pairs (`0..vocab_rows`, ordered
    /// descending by logit).
    ///
    /// Returns `Some(token_id)` **only** when mathematically guaranteed bit-identical to
    /// [`Self::choose_from_logits`] over the full vocabulary; otherwise returns `None`.
    pub fn try_choose_from_topk(&self, pos: u64, top_pairs: &[(u32, f32)]) -> Option<u32> {
        self.try_choose_from_topk_inner(pos, None, top_pairs, None)
    }

    /// Exact fast path over precomputed GPU top-K `(token_id, logit)` pairs plus optional
    /// full-vocab [`VocabTailStats`] and `prior` history.
    ///
    /// Supports:
    /// - Greedy (`temperature == 0 || top_k == 1 || top_p == 0`) with masks and monotonic positive penalties,
    /// - Sampled `top_k > 0` with strict gap at the `top_k` boundary (including monotonic positive penalties),
    /// - Sampled `top_k == 0` (`top_p < 1.0` and/or `min_p > 0.0`) using the exact Dual-T Hölder tail
    ///   bound for `0 < T <= 2.0` (including monotonic positive penalties).
    ///
    /// Returns `Some(token_id)` **only** when mathematically guaranteed bit-identical to
    /// [`Self::choose_from_logits`] over the full vocabulary; otherwise returns `None`.
    pub fn try_choose_from_topk_with_stats(
        &self,
        pos: u64,
        prior: &[u32],
        top_pairs: &[(u32, f32)],
        stats: Option<VocabTailStats>,
    ) -> Option<u32> {
        self.try_choose_from_topk_inner(pos, Some(prior), top_pairs, stats)
    }

    fn try_choose_from_topk_inner(
        &self,
        pos: u64,
        prior: Option<&[u32]>,
        top_pairs: &[(u32, f32)],
        stats: Option<VocabTailStats>,
    ) -> Option<u32> {
        let (probs, exact_sum_w) = self.try_dist_from_topk_inner(prior, top_pairs, stats)?;
        if probs.len() == 1 {
            return Some(probs[0].0);
        }
        let u = uniform(self.seed_root, pos);
        // When `top_k == 0` used the bounded tail fast path, `top_sum` differs slightly from full
        // `sum_w` before Step 7 renormalization cancels it to ~2 ULPs. Guard against the 1e-11
        // chance `u` sits right on an interior CDF boundary by falling back to full logits.
        let mut cum = 0.0_f64;
        for (i, &(id, p)) in probs.iter().enumerate() {
            cum += p;
            if !exact_sum_w && i + 1 < probs.len() && (cum - u).abs() <= 1e-11 {
                return None;
            }
            if cum > u {
                return Some(id);
            }
        }
        Some(probs.last().map(|&(id, _)| id).unwrap_or(0))
    }

    /// Compute the exact post-transform normalized target probability distribution `(id, p)` from
    /// precomputed GPU top-K pairs when provably sufficient, avoiding full-vocab host readback.
    pub fn try_dist_from_topk(&self, top_pairs: &[(u32, f32)]) -> Option<Vec<(u32, f64)>> {
        self.try_dist_from_topk_inner(None, top_pairs, None)
            .map(|(d, _)| d)
    }

    /// Compute the exact post-transform normalized target probability distribution `(id, p)` from
    /// precomputed GPU top-K pairs, `prior` history, and optional full-vocab [`VocabTailStats`].
    pub fn try_dist_from_topk_with_stats(
        &self,
        prior: &[u32],
        top_pairs: &[(u32, f32)],
        stats: Option<VocabTailStats>,
    ) -> Option<Vec<(u32, f64)>> {
        self.try_dist_from_topk_inner(Some(prior), top_pairs, stats)
            .map(|(d, _)| d)
    }

    fn try_dist_from_topk_inner(
        &self,
        prior: Option<&[u32]>,
        top_pairs: &[(u32, f32)],
        stats: Option<VocabTailStats>,
    ) -> Option<(Vec<(u32, f64)>, bool)> {
        if top_pairs.is_empty() || !self.params.logit_bias.is_empty() {
            return None;
        }
        let rep_active =
            self.params.repetition_penalty != 0.0 && self.params.repetition_penalty != 1.0;
        let pres_active = self.params.presence_penalty != 0.0;
        let freq_active = self.params.frequency_penalty != 0.0;
        let any_pen_param = rep_active || pres_active || freq_active;
        let prior_slice = match prior {
            Some(p) => p,
            None => {
                if any_pen_param {
                    return None;
                }
                &[]
            }
        };
        let has_penalties = any_pen_param && !prior_slice.is_empty();
        if has_penalties {
            // Only monotonically non-increasing penalties preserve `x'_j <= x_j <= raw_tail`
            // for every omitted token `j`.
            if (rep_active
                && !(self.params.repetition_penalty >= 1.0
                    && self.params.repetition_penalty.is_finite()))
                || (pres_active
                    && !(self.params.presence_penalty >= 0.0
                        && self.params.presence_penalty.is_finite()))
                || (freq_active
                    && !(self.params.frequency_penalty >= 0.0
                        && self.params.frequency_penalty.is_finite()))
            {
                return None;
            }
        }

        let vocab_end = self.defined_vocab as usize;
        let in_vocab_count = top_pairs
            .iter()
            .filter(|&&(id, _)| id < self.defined_vocab)
            .count();
        let exhaustive = in_vocab_count >= vocab_end;
        let raw_tail = top_pairs.last().expect("non-empty checked").1;
        if !exhaustive && raw_tail.is_infinite() && raw_tail > 0.0 {
            return None;
        }
        let all_finite_present = exhaustive || raw_tail.is_nan() || raw_tail == f32::NEG_INFINITY;

        // Track exact prior frequencies only for ids present in `top_pairs` (<= 64 entries).
        let pen_counts: Option<HashMap<u32, u32>> = has_penalties.then(|| {
            let mut counts: HashMap<u32, u32> = HashMap::with_capacity(top_pairs.len());
            for &(id, _) in top_pairs {
                if id < self.defined_vocab {
                    counts.entry(id).or_insert(0);
                }
            }
            for &id in prior_slice {
                if let Some(c) = counts.get_mut(&id) {
                    *c += 1;
                }
            }
            counts
        });

        let apply_pen = |id: u32, raw_s: f32| -> f32 {
            let mut s = raw_s;
            if let Some(ref counts) = pen_counts
                && let Some(&count) = counts.get(&id)
                && count > 0
            {
                if rep_active {
                    let r = self.params.repetition_penalty;
                    if s > 0.0 {
                        s /= r;
                    } else {
                        s *= r;
                    }
                }
                if pres_active {
                    s -= self.params.presence_penalty;
                }
                if freq_active {
                    s -= self.params.frequency_penalty * (count as f32);
                }
            }
            s
        };

        // Greedy (`temperature == 0 || top_k == 1 || top_p == 0`):
        if self.is_greedy_mode() {
            let mut best_id: Option<u32> = None;
            let mut best_val = f32::NEG_INFINITY;
            for &(id, raw_s) in top_pairs {
                if id >= self.defined_vocab || self.masked.contains(id) {
                    continue;
                }
                let s = apply_pen(id, raw_s);
                if s.is_nan() || s == f32::NEG_INFINITY {
                    continue;
                }
                if best_id.is_none()
                    || s > best_val
                    || (s == best_val && id < best_id.unwrap_or(u32::MAX))
                {
                    best_val = s;
                    best_id = Some(id);
                }
            }
            if let Some(id) = best_id {
                if !has_penalties || all_finite_present || best_val > raw_tail {
                    return Some((vec![(id, 1.0)], true));
                }
                return None;
            }
            if all_finite_present {
                return Some((
                    vec![(first_unmasked_id(vocab_end, &self.masked_ids), 1.0)],
                    true,
                ));
            }
            return None;
        }

        if !(1e-5..1e5).contains(&self.params.temperature) {
            return None;
        }
        let temp = self.params.temperature as f64;

        let mut valid: Vec<(u32, f32)> = Vec::with_capacity(top_pairs.len());
        for &(id, raw_s) in top_pairs {
            if id >= self.defined_vocab || self.masked.contains(id) {
                continue;
            }
            let s = apply_pen(id, raw_s);
            if s.is_nan() || s == f32::NEG_INFINITY {
                continue;
            }
            if !s.is_finite() {
                return None;
            }
            valid.push((id, s));
        }

        let k = self.params.top_k as usize;
        if k > 0 {
            if !all_finite_present {
                if valid.len() < k {
                    return None;
                }
                valid.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let boundary_f32 = valid[k - 1].1;
                let boundary_s = (boundary_f32 as f64) / temp;
                let tail_s = (raw_tail as f64) / temp;
                if !(boundary_f32 > raw_tail && boundary_s > tail_s) {
                    return None;
                }
            }
            let candidates: Vec<(u32, f64)> = valid
                .into_iter()
                .map(|(id, s)| (id, (s as f64) / temp))
                .collect();
            return Some((self.dist_from_candidates(candidates, vocab_end), true));
        }

        // Sampled `top_k == 0`: if every finite candidate is already in `valid`, delegate directly.
        if all_finite_present {
            let candidates: Vec<(u32, f64)> = valid
                .into_iter()
                .map(|(id, s)| (id, (s as f64) / temp))
                .collect();
            return Some((self.dist_from_candidates(candidates, vocab_end), true));
        }

        if self.params.top_p >= 1.0 && self.params.min_p <= 0.0 {
            return None;
        }
        if valid.is_empty() {
            return None;
        }

        let mut scored: Vec<(u32, f64)> = valid
            .into_iter()
            .map(|(id, s)| (id, (s as f64) / temp))
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_s = scored[0].1;
        let s_bound = (raw_tail as f64) / temp;
        if max_s <= s_bound {
            return None;
        }

        let mut ws: Vec<(u32, f64, f64)> = Vec::with_capacity(scored.len());
        let mut top_sum = 0.0_f64;
        for &(id, s) in &scored {
            let w = (s - max_s).exp();
            top_sum += w;
            ws.push((id, s, w));
        }

        let n_rem = vocab_end.saturating_sub(ws.len());
        let naive_tail = (n_rem as f64) * (s_bound - max_s).exp();
        let tail_upper =
            match stats.and_then(|st| holder_tail_bound(top_pairs, st, raw_tail, temp, max_s)) {
                Some(lse_bound) => naive_tail.min(lse_bound),
                None => naive_tail,
            };
        if !tail_upper.is_finite() {
            return None;
        }

        let sum_lo = top_sum;
        let sum_hi = top_sum + tail_upper;
        if !(sum_lo > 0.0 && sum_hi.is_finite()) {
            return None;
        }

        const EPS: f64 = 1e-9;
        let mut keep: Option<usize> = None;

        // Find `keep` strictly inside `ws` that is invariant across all `sum_w in [sum_lo, sum_hi]`:
        // - For every `m < keep` (`m >= 1`): `cum_w(m) / sum_lo < top_p - EPS`
        // - At `m = keep`: `cum_w(keep) / sum_hi >= top_p + EPS`
        // - `ws[keep - 1].1 > s_bound` (strict gap above all omitted tokens)
        if self.params.top_p < 1.0 {
            let top_p = self.params.top_p as f64;
            let mut cum_w = 0.0_f64;
            for (i, &(_, s, w)) in ws.iter().enumerate() {
                if i > 0 && (cum_w / sum_lo) >= top_p - EPS {
                    break;
                }
                cum_w += w;
                if (cum_w / sum_hi) >= top_p + EPS {
                    if s > s_bound {
                        keep = Some(i + 1);
                    }
                    break;
                }
            }
        }

        if let Some(mut k_tp) = keep {
            if self.params.min_p > 0.0 {
                let min_p = self.params.min_p as f64;
                let mut keep_mp = 1usize;
                for (i, &(_, _, w)) in ws[..k_tp].iter().enumerate().skip(1) {
                    if (w - min_p).abs() <= EPS {
                        return None;
                    }
                    if w >= min_p {
                        keep_mp = i + 1;
                    } else {
                        break;
                    }
                }
                k_tp = keep_mp;
            }
            keep = Some(k_tp);
        } else if self.params.min_p > 0.0 {
            let min_p = self.params.min_p as f64;
            let w_bound = (s_bound - max_s).exp();
            if w_bound >= min_p - EPS {
                return None;
            }
            let mut keep_mp = 1usize;
            for (i, &(_, _, w)) in ws.iter().enumerate().skip(1) {
                if (w - min_p).abs() <= EPS {
                    return None;
                }
                if w >= min_p {
                    keep_mp = i + 1;
                } else {
                    break;
                }
            }
            if ws[keep_mp - 1].1 <= s_bound {
                return None;
            }
            if self.params.top_p < 1.0 && keep_mp > 1 {
                let top_p = self.params.top_p as f64;
                let cum_above: f64 = ws[..keep_mp - 1].iter().map(|&(_, _, w)| w).sum();
                if (cum_above / sum_lo) >= top_p - EPS {
                    return None;
                }
            }
            keep = Some(keep_mp);
        }

        let keep = keep?;
        let kept_sum: f64 = ws[..keep].iter().map(|&(_, _, w)| w).sum();
        if !(kept_sum > 0.0 && kept_sum.is_finite()) {
            return None;
        }
        let probs: Vec<(u32, f64)> = ws[..keep]
            .iter()
            .map(|&(id, _, w)| (id, w / kept_sum))
            .collect();
        Some((probs, false))
    }

    /// Compute the exact post-transform normalized target probability distribution `(id, p)` from
    /// full host logits (`0..vocab_end`). Uses the fast linear `top_k == 0` filter when applicable.
    pub fn dist_from_logits(&self, prior: &[u32], logits: &[f32]) -> Vec<(u32, f64)> {
        if logits.is_empty() {
            return vec![(0, 1.0)];
        }
        let vocab_end = (self.defined_vocab as usize).min(logits.len());
        let modified: Option<Vec<f32>> = self
            .has_score_mods(prior)
            .then(|| self.apply_score_mods(prior, logits, vocab_end));
        let scores: &[f32] = modified.as_deref().unwrap_or(&logits[..vocab_end]);

        if self.is_greedy_mode() {
            return vec![(argmax_lowest_id_fast(scores, vocab_end, &self.masked), 1.0)];
        }

        let top_k = self.params.top_k as usize;
        if top_k > 0
            && top_k <= TOP_K_FAST_MAX
            && top_k < vocab_end
            && (1e-5..1e5).contains(&self.params.temperature)
        {
            let temp = self.params.temperature as f64;
            let top = select_top_k_f32(scores, vocab_end, top_k, &self.masked);
            let candidates: Vec<(u32, f64)> = top
                .into_iter()
                .map(|(id, s)| (id, (s as f64) / temp))
                .collect();
            return self.dist_from_candidates(candidates, vocab_end);
        }

        if self.params.top_k == 0
            && (self.params.top_p < 1.0 || self.params.min_p > 0.0)
            && let Some(dist) = self.try_dist_top_k_zero_fast(scores, vocab_end)
        {
            return dist;
        }

        let temp = self.params.temperature as f64;
        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(scores.len());
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || self.masked.contains(id) {
                continue;
            }
            candidates.push((id, (s as f64) / temp));
        }
        self.dist_from_candidates(candidates, vocab_end)
    }

    fn try_dist_top_k_zero_fast(
        &self,
        scores: &[f32],
        vocab_end: usize,
    ) -> Option<Vec<(u32, f64)>> {
        if !(1e-5..1e5).contains(&self.params.temperature) {
            return None;
        }
        let temp = self.params.temperature as f64;

        let max_f32 = match find_max_unmasked_f32(scores, vocab_end, &self.masked) {
            MaxUnmasked::NoneValid => {
                return Some(vec![(first_unmasked_id_fast(vocab_end, &self.masked), 1.0)]);
            }
            MaxUnmasked::HasPosInf => return None,
            MaxUnmasked::Finite(v) => v,
        };
        let max_s = (max_f32 as f64) / temp;

        if let Some(probs) =
            self.try_top_k_zero_binned_dist(scores, vocab_end, max_f32, max_s, temp)
        {
            return Some(probs);
        }

        const HEAD_CUTOFF: f64 = 14.0;
        const TAIL_CUTOFF: f64 = 45.0;
        let head_thresh = max_s - HEAD_CUTOFF;
        let tail_thresh = max_s - TAIL_CUTOFF;

        let mut head: Vec<(u32, f64, f64)> = Vec::with_capacity(256);
        let mut tail_w = 0.0_f64;
        for (i, &s) in scores.iter().take(vocab_end).enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || self.masked.contains(id) {
                continue;
            }
            let scaled = (s as f64) / temp;
            if scaled >= head_thresh {
                head.push((id, scaled, (scaled - max_s).exp()));
            } else if scaled >= tail_thresh {
                tail_w += (scaled - max_s).exp();
            }
        }
        head.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut head_w = 0.0_f64;
        for &(_, _, w) in &head {
            head_w += w;
        }
        let sum_w = head_w + tail_w;
        if !(sum_w > 0.0 && sum_w.is_finite()) {
            return None;
        }

        let mut probs: Vec<(u32, f64)> = head.iter().map(|&(id, _, w)| (id, w / sum_w)).collect();
        let mut sufficient = false;

        if self.params.top_p < 1.0 {
            let top_p = self.params.top_p as f64;
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for (i, &(_, p)) in probs.iter().enumerate() {
                if i == 0 || cum < top_p {
                    keep = i + 1;
                    cum += p;
                } else {
                    break;
                }
            }
            if cum >= top_p {
                probs.truncate(keep);
                sufficient = true;
            }
        }

        if self.params.min_p > 0.0 {
            let min_p = self.params.min_p as f64;
            if !sufficient && (-HEAD_CUTOFF).exp() < min_p * (1.0 - 1e-9) {
                sufficient = true;
            }
            if sufficient {
                let threshold = min_p * probs[0].1;
                let mut keep = 1usize;
                for (i, &(_, p)) in probs.iter().enumerate().skip(1) {
                    if p >= threshold {
                        keep = i + 1;
                    } else {
                        break;
                    }
                }
                probs.truncate(keep);
            }
        }

        if !sufficient {
            return None;
        }
        let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        if !(kept_sum > 0.0 && kept_sum.is_finite()) {
            return None;
        }
        for (_, p) in &mut probs {
            *p /= kept_sum;
        }
        Some(probs)
    }

    /// Sample one token deterministically from normalized distribution `dist` (`Σ p = 1.0`)
    /// using `uniform(self.seed_root, pos)`.
    pub fn sample_from_dist(&self, pos: u64, dist: &[(u32, f64)]) -> u32 {
        if dist.is_empty() {
            return first_unmasked_id(self.defined_vocab as usize, &self.masked_ids);
        }
        let u = uniform(self.seed_root, pos);
        let mut cum = 0.0_f64;
        for &(id, p) in dist {
            cum += p;
            if cum > u {
                return id;
            }
        }
        dist.last().map_or_else(
            || first_unmasked_id(self.defined_vocab as usize, &self.masked_ids),
            |&(id, _)| id,
        )
    }

    /// Provably exact Block Verification (Sun et al., ICLR 2025, Algorithm 2) along a primary
    /// draft chain `draft_ids` (`x_1..x_gamma`).
    ///
    /// Given proposal distributions `proposal_qs[0..gamma]` (`q_1..q_gamma`, each `Σ q = 1.0`) and
    /// target distributions `target_ps[0..gamma]` (`p_1..p_gamma`, each `Σ p = 1.0`):
    /// - Forward pass (`f64`): `r[0] = 1.0`; for `i = 1..=gamma`:
    ///   `r[i] = min(1.0, r[i-1] * p_i(x_i) / q_i(x_i))` if `q_i(x_i) > 0.0`, else `0.0`.
    /// - Backward pass (`i = gamma` down to `1`):
    ///   - At `i == gamma`: accept all `gamma` tokens with probability `r[gamma]`.
    ///   - For `i = gamma - 1` down to `1`: compute `Z_{i+1} = Σ_y min(r[i] * p_{i+1}(y), q_{i+1}(y))`
    ///     in `O(|supp(p_{i+1})| + |supp(q_{i+1})|)`; if `1 - Z_{i+1} > 1e-15`, accept `tau = i`
    ///     with probability `alpha_i = clamp((r[i] - Z_{i+1}) / (1 - Z_{i+1}), 0, 1)` and emit
    ///     the exact normalized residual `norm(max(0, r[i] * p_{i+1} - q_{i+1}))`.
    /// - If no prefix `i >= 1` accepts, return `tau = 0` with `norm(max(0, p_1 - q_1))`.
    ///
    /// By backward induction, every accepted prefix `(x_1..x_tau)` plus recovery/bonus token
    /// follows the exact joint target distribution `∏ p_t(y_t | y_{<t})` with zero bias.
    pub fn verify_lossless_block(
        &self,
        pos0: u64,
        draft_ids: &[u32],
        proposal_qs: &[&[(u32, f64)]],
        target_ps: &[&[(u32, f64)]],
    ) -> BlockVerifyResult {
        let gamma = draft_ids.len();
        assert_eq!(proposal_qs.len(), gamma, "proposal_qs length mismatch");
        assert_eq!(target_ps.len(), gamma, "target_ps length mismatch");
        if gamma == 0 {
            return BlockVerifyResult::AcceptAll;
        }
        if target_ps[0].is_empty() {
            return BlockVerifyResult::AcceptPrefix {
                accepted: 0,
                residual: vec![(
                    first_unmasked_id(self.defined_vocab as usize, &self.masked_ids),
                    1.0,
                )],
            };
        }

        const BLOCK_ACCEPT_RNG_DOMAIN: u64 = 0xB10C_4CC3_5EED_2025;
        let block_root = self.seed_root ^ BLOCK_ACCEPT_RNG_DOMAIN;

        self.verify_lossless_block_with_draws(draft_ids, proposal_qs, target_ps, |i| {
            uniform(block_root, pos0.wrapping_mul(32).wrapping_add(i as u64))
        })
    }

    fn verify_lossless_block_with_draws(
        &self,
        draft_ids: &[u32],
        proposal_qs: &[&[(u32, f64)]],
        target_ps: &[&[(u32, f64)]],
        mut draw_u: impl FnMut(usize) -> f64,
    ) -> BlockVerifyResult {
        let gamma = draft_ids.len();
        let mut r = Vec::with_capacity(gamma + 1);
        r.push(1.0_f64);
        for i in 0..gamma {
            let x_i = draft_ids[i];
            let p_i = lookup_prob(target_ps[i], x_i);
            let q_i = lookup_prob(proposal_qs[i], x_i);
            let r_next = if r[i] <= 0.0
                || p_i <= 0.0
                || !p_i.is_finite()
                || q_i <= 0.0
                || !q_i.is_finite()
            {
                0.0
            } else {
                let ratio = r[i] * (p_i / q_i);
                if ratio.is_nan() {
                    0.0
                } else {
                    ratio.clamp(0.0, 1.0)
                }
            };
            r.push(r_next);
        }

        // Backward pass: i = gamma down to 1.
        let u_gamma = draw_u(gamma);
        if r[gamma] > 0.0 && (r[gamma] >= 1.0 || u_gamma < r[gamma]) {
            return BlockVerifyResult::AcceptAll;
        }

        for i in (1..gamma).rev() {
            if r[i] <= 0.0 {
                continue;
            }
            let z_next = overlap_mass(r[i], target_ps[i], proposal_qs[i]);
            if 1.0 - z_next > 1e-15 {
                let alpha_i = ((r[i] - z_next) / (1.0 - z_next)).clamp(0.0, 1.0);
                let u_i = draw_u(i);
                if alpha_i > 0.0 && u_i < alpha_i {
                    let residual = positive_residual(r[i], target_ps[i], proposal_qs[i]);
                    if !residual.is_empty() {
                        return BlockVerifyResult::AcceptPrefix {
                            accepted: i,
                            residual,
                        };
                    }
                }
            }
        }

        let mut residual = positive_residual(1.0, target_ps[0], proposal_qs[0]);
        if residual.is_empty() {
            let sum: f64 = target_ps[0].iter().map(|&(_, p)| p.max(0.0)).sum();
            if sum > 0.0 && sum.is_finite() {
                let inv = 1.0 / sum;
                residual = target_ps[0]
                    .iter()
                    .filter(|&&(_, p)| p > 0.0)
                    .map(|&(id, p)| (id, p * inv))
                    .collect();
            } else {
                residual = vec![(
                    first_unmasked_id(self.defined_vocab as usize, &self.masked_ids),
                    1.0,
                )];
            }
        }
        BlockVerifyResult::AcceptPrefix {
            accepted: 0,
            residual,
        }
    }

    /// Exact lossless multi-branch speculative rejection sampling (SpecInfer / Leviathan).
    ///
    /// Given the exact normalized target distribution `target` (`Σ p = 1.0`) and distinct children
    /// `(cand_id, q_j)` where each `cand_id` was sampled from the valid normalized proposal
    /// distribution `q_j` (`Σ q_j = 1.0`, independent of `target`):
    ///
    /// - For each child `j` in exact sampling order:
    ///   accept `cand_id` with probability `min(1, p_cur(cand_id) / q_j(cand_id))`;
    ///   on rejection, update `p_cur(x) <- norm(max(0, p_cur(x) - q_j(x)))`.
    /// - If all children reject, sample the correction token from the final residual `p_cur`.
    ///
    /// Returns `(Some(child_idx), accepted_token_id)` on acceptance, or `(None, correction_id)` on
    /// rejection. By induction, the emitted token follows `target` identically with zero bias.
    pub fn verify_lossless_children(
        &self,
        pos: u64,
        target: &[(u32, f64)],
        children: &[(u32, &[(u32, f64)])],
    ) -> (Option<usize>, u32) {
        if target.is_empty() {
            return (
                None,
                first_unmasked_id(self.defined_vocab as usize, &self.masked_ids),
            );
        }

        const ACCEPT_RNG_DOMAIN: u64 = 0xA5A5_5A5A_1357_9BDF;
        let accept_root = self.seed_root ^ ACCEPT_RNG_DOMAIN;

        let mut rem: Vec<(u32, f64)> = target.to_vec();

        for (j, &(cand_id, q_j)) in children.iter().enumerate() {
            if q_j.is_empty() {
                continue;
            }
            let p_c = lookup_prob(&rem, cand_id);
            let q_c = lookup_prob(q_j, cand_id);

            let accept_p = if q_c > 0.0 { (p_c / q_c).min(1.0) } else { 0.0 };

            let u_acc = uniform(accept_root, pos.wrapping_mul(32).wrapping_add(j as u64));
            if accept_p >= 1.0 || u_acc < accept_p {
                return (Some(j), cand_id);
            }

            // Rejected: exact residual `p_next(x) = norm(max(0, rem(x) - q_j(x)))`.
            let q_map = (rem.len() > 64 && q_j.len() > 8).then(|| build_prob_map(q_j));
            let mut new_sum = 0.0_f64;
            for (id, p) in &mut rem {
                let qx = if let Some(ref map) = q_map {
                    map.get(id).copied().unwrap_or(0.0)
                } else {
                    q_j.iter()
                        .find(|&&(qid, _)| qid == *id)
                        .map_or(0.0, |&(_, q)| q)
                };
                *p = (*p - qx).max(0.0);
                new_sum += *p;
            }
            if new_sum <= 1e-15 {
                if p_c > 0.0 {
                    return (Some(j), cand_id);
                }
                // `rem` was numerically exhausted; fall back cleanly to target.
                rem = target.to_vec();
                break;
            }
            let inv = 1.0 / new_sum;
            rem.retain_mut(|(_, p)| {
                *p *= inv;
                *p > 0.0
            });
        }

        (None, self.sample_from_dist(pos, &rem))
    }

    fn dist_from_candidates(
        &self,
        mut candidates: Vec<(u32, f64)>,
        vocab_end: usize,
    ) -> Vec<(u32, f64)> {
        if candidates.is_empty() {
            return vec![(first_unmasked_id(vocab_end, &self.masked_ids), 1.0)];
        }

        let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

        if self.params.top_k > 0 && (self.params.top_k as usize) < candidates.len() {
            let k = self.params.top_k as usize;
            candidates.select_nth_unstable_by(k - 1, cmp);
            candidates.truncate(k);
        }
        candidates.sort_unstable_by(cmp);

        // Step 6: softmax in f64, then top_p, then min_p
        let max_s = candidates[0].1;
        let mut probs: Vec<(u32, f64)> = Vec::with_capacity(candidates.len());
        let mut sum_w = 0.0_f64;
        for &(id, s) in &candidates {
            let w = if max_s.is_infinite() {
                if s.is_infinite() { 1.0 } else { 0.0 }
            } else {
                (s - max_s).exp()
            };
            sum_w += w;
            probs.push((id, w));
        }
        for (_, p) in &mut probs {
            *p /= sum_w;
        }

        // top_p: keep each id whose cumulative mass strictly above it is < top_p (top id always kept)
        if self.params.top_p < 1.0 {
            let top_p = self.params.top_p as f64;
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for (i, &(_, p)) in probs.iter().enumerate() {
                if i == 0 || cum < top_p {
                    keep = i + 1;
                    cum += p;
                } else {
                    break;
                }
            }
            probs.truncate(keep);
        }

        // min_p: keep each id with p >= min_p * p_top (top id always kept)
        if self.params.min_p > 0.0 {
            let threshold = (self.params.min_p as f64) * probs[0].1;
            let mut keep = 1usize;
            for (i, &(_, p)) in probs.iter().enumerate().skip(1) {
                if p >= threshold {
                    keep = i + 1;
                } else {
                    break;
                }
            }
            probs.truncate(keep);
        }

        let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        if kept_sum > 0.0 {
            for (_, p) in &mut probs {
                *p /= kept_sum;
            }
        }
        probs
    }

    fn choose_from_candidates(
        &self,
        pos: u64,
        mut candidates: Vec<(u32, f64)>,
        vocab_end: usize,
    ) -> u32 {
        if candidates.is_empty() {
            return first_unmasked_id(vocab_end, &self.masked_ids);
        }

        let cmp = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));

        if self.params.top_k > 0 && (self.params.top_k as usize) < candidates.len() {
            let k = self.params.top_k as usize;
            candidates.select_nth_unstable_by(k - 1, cmp);
            candidates.truncate(k);
        }
        candidates.sort_unstable_by(cmp);

        // Step 6: softmax in f64, then top_p, then min_p
        let max_s = candidates[0].1;
        let mut probs: Vec<(u32, f64)> = Vec::with_capacity(candidates.len());
        let mut sum_w = 0.0_f64;
        for &(id, s) in &candidates {
            let w = if max_s.is_infinite() {
                if s.is_infinite() { 1.0 } else { 0.0 }
            } else {
                (s - max_s).exp()
            };
            sum_w += w;
            probs.push((id, w));
        }
        for (_, p) in &mut probs {
            *p /= sum_w;
        }

        // top_p: keep each id whose cumulative mass strictly above it is < top_p (top id always kept)
        if self.params.top_p < 1.0 {
            let top_p = self.params.top_p as f64;
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for (i, &(_, p)) in probs.iter().enumerate() {
                if i == 0 || cum < top_p {
                    keep = i + 1;
                    cum += p;
                } else {
                    break;
                }
            }
            probs.truncate(keep);
        }

        // min_p: keep each id with p >= min_p * p_top (top id always kept)
        if self.params.min_p > 0.0 {
            let threshold = (self.params.min_p as f64) * probs[0].1;
            let mut keep = 1usize;
            for (i, &(_, p)) in probs.iter().enumerate().skip(1) {
                if p >= threshold {
                    keep = i + 1;
                } else {
                    break;
                }
            }
            probs.truncate(keep);
        }

        // Step 7: renormalize and pick by u = uniform(seed_root, pos)
        let kept_sum: f64 = probs.iter().map(|&(_, p)| p).sum();
        let u = uniform(self.seed_root, pos);
        let mut cum = 0.0_f64;
        for &(id, p) in &probs {
            cum += p / kept_sum;
            if cum > u {
                return id;
            }
        }
        probs.last().map(|&(id, _)| id).unwrap_or(0)
    }
}

/// Exact Dual-T Hölder upper bound on the omitted tail weight `Σ_{j omitted} exp(x'_j / T - max_s)`
/// for `0 < T <= 2.0`, using GPU full-vocab `(max_logit, sum_exp_t1, sum_exp_t2)`.
fn holder_tail_bound(
    top_pairs: &[(u32, f32)],
    stats: VocabTailStats,
    raw_tail: f32,
    temp: f64,
    max_s: f64,
) -> Option<f64> {
    if !(temp > 0.0 && temp <= 2.0) {
        return None;
    }
    if !stats.max_logit.is_finite()
        || !stats.sum_exp_t1.is_finite()
        || !stats.sum_exp_t2.is_finite()
        || stats.sum_exp_t1 <= 0.0
        || stats.sum_exp_t2 <= 0.0
        || !raw_tail.is_finite()
        || raw_tail > stats.max_logit
    {
        return None;
    }
    let m = stats.max_logit as f64;
    let x_k = raw_tail as f64;
    let (inv_t0, l_gpu) = if temp <= 1.0 {
        (1.0_f64, stats.sum_exp_t1 as f64)
    } else {
        (0.5_f64, stats.sum_exp_t2 as f64)
    };

    // Exact f64 sum over ALL finite entries in `top_pairs` (including masked or >= defined_vocab
    // entries that were present when the GPU accumulated `l_gpu`).
    let mut top_exp = 0.0_f64;
    for &(_, raw_v) in top_pairs {
        if raw_v.is_finite() {
            if raw_v > stats.max_logit {
                return None;
            }
            top_exp += (((raw_v as f64) - m) * inv_t0).exp();
        }
    }

    // Conservative FP32 reduction slack (GPU two-pass simd/tree reduction error is <= 1e-5 rel).
    const STATS_REL_SLACK: f64 = 1e-4;
    let l_hi = l_gpu * (1.0 + STATS_REL_SLACK);
    if !l_hi.is_finite() || top_exp > l_hi {
        return None;
    }
    let s_tail = (l_hi - top_exp).max(0.0);

    // Every omitted token j satisfies x'_j <= x_j <= x_k <= m and (1/T - 1/T_0) >= 0:
    //   exp(x'_j / T - max_s) <= exp((x_j - m) / T_0) * exp((x_k - m) * (1/T - 1/T_0) + (m / T - max_s))
    let inv_diff = (1.0 / temp - inv_t0).max(0.0);
    let exp_arg = (x_k - m) * inv_diff + (m / temp - max_s);
    if !exp_arg.is_finite() {
        return None;
    }
    let bound = s_tail * exp_arg.exp();
    bound.is_finite().then_some(bound)
}

/// Raw unmasked argmax over `logits` (lowest index on ties, `NaN` last), bit-identical to GPU
/// `Ops::argmax()` and `Ops::topk_vocab()` element 0.
pub fn raw_argmax_lowest_id(logits: &[f32]) -> u32 {
    let mut best_id: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best_id.is_none() || v > best_val {
            best_val = v;
            best_id = Some(i as u32);
        }
    }
    best_id.unwrap_or(0)
}

/// Upper `top_k` bound for the single-pass bounded min-heap selector (fits in ~8 KiB L1 cache).
const TOP_K_FAST_MAX: usize = 1024;

/// True iff candidate `a` ranks strictly ahead of `b` under `(value descending by total_cmp, id ascending)`.
#[inline(always)]
fn candidate_better(a: (u32, f32), b: (u32, f32)) -> bool {
    match a.1.total_cmp(&b.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.0 < b.0,
    }
}

/// Fast IEEE `v > thresh` lower guard for an ascending-id scan: if `val` is `-0.0` (`0x8000_0000`),
/// steps down 1 ULP to `-subnormal_min` (`0x8000_0001`) so `+0.0` (which beats `-0.0` under
/// `total_cmp`) enters the exact check.
#[inline(always)]
fn fast_gt_thresh(val: f32) -> f32 {
    if val.to_bits() == 0x8000_0000 {
        f32::from_bits(0x8000_0001)
    } else {
        val
    }
}

/// Sift down in a binary min-heap where `heap[0]` is the worst kept element (smallest `val` under
/// `total_cmp`, largest `id` on exact tie).
#[inline(always)]
fn heap_sift_down_worst(heap: &mut [(u32, f32)], mut idx: usize) {
    let len = heap.len();
    let item = heap[idx];
    loop {
        let left = (idx << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let worst_child = if right < len && candidate_better(heap[left], heap[right]) {
            right
        } else {
            left
        };
        if candidate_better(heap[worst_child], item) {
            break;
        }
        heap[idx] = heap[worst_child];
        idx = worst_child;
    }
    heap[idx] = item;
}

/// Exact single-pass O(V) top-`k` selector over `scores[..vocab_end]`, skipping `NaN`, `-inf`,
/// and `masked` IDs. Uses a 16-wide chunk comparison guard to skip >99.9% of vocabulary entries
/// before touching the `k`-element min-heap.
fn select_top_k_f32(
    scores: &[f32],
    vocab_end: usize,
    k: usize,
    masked: &MaskedLookup,
) -> Vec<(u32, f32)> {
    let slice = &scores[..vocab_end];
    let mut heap: Vec<(u32, f32)> = Vec::with_capacity(k);

    // Phase 1: fill the heap with the first `k` valid unmasked elements.
    let mut pos = 0usize;
    while pos < slice.len() && heap.len() < k {
        let s = slice[pos];
        let id = pos as u32;
        pos += 1;
        if s.is_nan() || s == f32::NEG_INFINITY || masked.contains(id) {
            continue;
        }
        heap.push((id, s));
    }
    if heap.len() < k || pos >= slice.len() {
        return heap;
    }

    // Build min-heap (worst element at `heap[0]`) in O(k).
    for idx in (0..heap.len() / 2).rev() {
        heap_sift_down_worst(&mut heap, idx);
    }

    // Phase 2: 16-wide SIMD-friendly threshold scan over the remaining vocabulary.
    // Because IDs strictly increase, a new token `(id, s)` can only enter once `s > fast_gt_thresh(heap[0].1)`.
    if heap[0].1 == f32::INFINITY {
        return heap;
    }
    let mut thresh = fast_gt_thresh(heap[0].1);
    let tail = &slice[pos..];
    let (chunks, rem) = tail.as_chunks::<16>();
    let mut base = pos;
    for chunk in chunks {
        let any = (chunk[0] > thresh)
            | (chunk[1] > thresh)
            | (chunk[2] > thresh)
            | (chunk[3] > thresh)
            | (chunk[4] > thresh)
            | (chunk[5] > thresh)
            | (chunk[6] > thresh)
            | (chunk[7] > thresh)
            | (chunk[8] > thresh)
            | (chunk[9] > thresh)
            | (chunk[10] > thresh)
            | (chunk[11] > thresh)
            | (chunk[12] > thresh)
            | (chunk[13] > thresh)
            | (chunk[14] > thresh)
            | (chunk[15] > thresh);
        if any {
            for (j, &s) in chunk.iter().enumerate() {
                if s > thresh {
                    let id = (base + j) as u32;
                    if !masked.contains(id) && candidate_better((id, s), heap[0]) {
                        heap[0] = (id, s);
                        heap_sift_down_worst(&mut heap, 0);
                        if heap[0].1 == f32::INFINITY {
                            return heap;
                        }
                        thresh = fast_gt_thresh(heap[0].1);
                    }
                }
            }
        }
        base += 16;
    }
    for (j, &s) in rem.iter().enumerate() {
        if s > thresh {
            let id = (base + j) as u32;
            if !masked.contains(id) && candidate_better((id, s), heap[0]) {
                heap[0] = (id, s);
                heap_sift_down_worst(&mut heap, 0);
                if heap[0].1 == f32::INFINITY {
                    return heap;
                }
                thresh = fast_gt_thresh(heap[0].1);
            }
        }
    }
    heap
}

enum MaxUnmasked {
    NoneValid,
    HasPosInf,
    Finite(f32),
}

/// Find maximum unmasked finite `f32` value in `scores[..vocab_end]` via 16-wide chunked guard.
fn find_max_unmasked_f32(scores: &[f32], vocab_end: usize, masked: &MaskedLookup) -> MaxUnmasked {
    let slice = &scores[..vocab_end];
    let mut best = f32::NEG_INFINITY;
    let mut thresh = f32::NEG_INFINITY;
    let mut any_valid = false;

    let (chunks, rem) = slice.as_chunks::<16>();
    let mut base = 0usize;
    for chunk in chunks {
        let any = (chunk[0] > thresh)
            | (chunk[1] > thresh)
            | (chunk[2] > thresh)
            | (chunk[3] > thresh)
            | (chunk[4] > thresh)
            | (chunk[5] > thresh)
            | (chunk[6] > thresh)
            | (chunk[7] > thresh)
            | (chunk[8] > thresh)
            | (chunk[9] > thresh)
            | (chunk[10] > thresh)
            | (chunk[11] > thresh)
            | (chunk[12] > thresh)
            | (chunk[13] > thresh)
            | (chunk[14] > thresh)
            | (chunk[15] > thresh);
        if any {
            for (j, &s) in chunk.iter().enumerate() {
                if s > thresh {
                    let id = (base + j) as u32;
                    if !masked.contains(id) {
                        if !s.is_finite() {
                            return MaxUnmasked::HasPosInf;
                        }
                        if !any_valid || s.total_cmp(&best).is_gt() {
                            best = s;
                            thresh = fast_gt_thresh(best);
                            any_valid = true;
                        }
                    }
                }
            }
        }
        base += 16;
    }
    for (j, &s) in rem.iter().enumerate() {
        if s > thresh {
            let id = (base + j) as u32;
            if !masked.contains(id) {
                if !s.is_finite() {
                    return MaxUnmasked::HasPosInf;
                }
                if !any_valid || s.total_cmp(&best).is_gt() {
                    best = s;
                    thresh = fast_gt_thresh(best);
                    any_valid = true;
                }
            }
        }
    }
    if any_valid {
        MaxUnmasked::Finite(best)
    } else {
        MaxUnmasked::NoneValid
    }
}

fn argmax_lowest_id_fast(scores: &[f32], vocab_end: usize, masked: &MaskedLookup) -> u32 {
    let slice = &scores[..vocab_end];
    let mut best_id: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;

    let (chunks, rem) = slice.as_chunks::<16>();
    let mut base = 0usize;
    for chunk in chunks {
        let any = (chunk[0] > best_val)
            | (chunk[1] > best_val)
            | (chunk[2] > best_val)
            | (chunk[3] > best_val)
            | (chunk[4] > best_val)
            | (chunk[5] > best_val)
            | (chunk[6] > best_val)
            | (chunk[7] > best_val)
            | (chunk[8] > best_val)
            | (chunk[9] > best_val)
            | (chunk[10] > best_val)
            | (chunk[11] > best_val)
            | (chunk[12] > best_val)
            | (chunk[13] > best_val)
            | (chunk[14] > best_val)
            | (chunk[15] > best_val);
        if any {
            for (j, &s) in chunk.iter().enumerate() {
                if s > best_val {
                    let id = (base + j) as u32;
                    if !masked.contains(id) {
                        best_val = s;
                        best_id = Some(id);
                    }
                }
            }
        }
        base += 16;
    }
    for (j, &s) in rem.iter().enumerate() {
        if s > best_val {
            let id = (base + j) as u32;
            if !masked.contains(id) {
                best_val = s;
                best_id = Some(id);
            }
        }
    }
    best_id.unwrap_or_else(|| first_unmasked_id_fast(vocab_end, masked))
}

fn first_unmasked_id_fast(vocab_end: usize, masked: &MaskedLookup) -> u32 {
    for id in 0..vocab_end as u32 {
        if !masked.contains(id) {
            return id;
        }
    }
    0
}

#[cfg_attr(not(test), allow(dead_code))]
fn argmax_lowest_id(scores: &[f32], vocab_end: usize, masked_ids: &[u32]) -> u32 {
    let mut best_id: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    let has_masks = !masked_ids.is_empty();

    for (i, &s) in scores.iter().take(vocab_end).enumerate() {
        let id = i as u32;
        if s.is_nan() || (has_masks && masked_ids.contains(&id)) {
            continue;
        }
        if s > best_val {
            best_val = s;
            best_id = Some(id);
        }
    }

    best_id.unwrap_or_else(|| first_unmasked_id(vocab_end, masked_ids))
}

fn first_unmasked_id(vocab_end: usize, masked_ids: &[u32]) -> u32 {
    for id in 0..vocab_end as u32 {
        if !masked_ids.contains(&id) {
            return id;
        }
    }
    0
}

fn lookup_prob(dist: &[(u32, f64)], target_id: u32) -> f64 {
    let mut sum = 0.0_f64;
    for &(id, p) in dist {
        if id == target_id && p > 0.0 {
            sum += p;
        }
    }
    sum
}

fn build_prob_map(dist: &[(u32, f64)]) -> HashMap<u32, f64> {
    let mut map = HashMap::with_capacity(dist.len());
    for &(id, p) in dist {
        if p > 0.0 {
            *map.entry(id).or_insert(0.0) += p;
        }
    }
    map
}

/// Compute `Z = Σ_y min(scale * p(y), q(y))` in `O(|supp(p)| + |supp(q)|)`.
fn overlap_mass(scale: f64, p: &[(u32, f64)], q: &[(u32, f64)]) -> f64 {
    if scale <= 0.0 || p.is_empty() || q.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    if q.len() <= p.len() {
        let q_map = build_prob_map(q);
        for &(id, pv) in p {
            if pv > 0.0
                && let Some(&qv) = q_map.get(&id)
                && qv > 0.0
            {
                sum += (scale * pv).min(qv);
            }
        }
    } else {
        let p_map = build_prob_map(p);
        for &(id, qv) in q {
            if qv > 0.0
                && let Some(&pv) = p_map.get(&id)
                && pv > 0.0
            {
                sum += (scale * pv).min(qv);
            }
        }
    }
    sum
}

/// Compute normalized `norm(max(0.0, scale * p(y) - q(y)))` in `O(|supp(p)| + |supp(q)|)`.
fn positive_residual(scale: f64, p: &[(u32, f64)], q: &[(u32, f64)]) -> Vec<(u32, f64)> {
    if scale <= 0.0 || p.is_empty() {
        return Vec::new();
    }
    let q_map = build_prob_map(q);
    let mut res = Vec::new();
    let mut sum = 0.0_f64;
    for &(id, pv) in p {
        if pv <= 0.0 {
            continue;
        }
        let qv = q_map.get(&id).copied().unwrap_or(0.0);
        let diff = scale * pv - qv;
        if diff > 0.0 {
            res.push((id, diff));
            sum += diff;
        }
    }
    if !(sum > 0.0 && sum.is_finite()) {
        return Vec::new();
    }
    let inv = 1.0 / sum;
    res.retain_mut(|(_, prob)| {
        *prob *= inv;
        *prob > 0.0 && prob.is_finite()
    });
    res
}

/// Standard 64-bit SplitMix64 mixing function.
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Pure uniform draw in `[0.0, 1.0)` using 53 bits of `splitmix64(splitmix64(root) ^ pos)` (§9.2).
pub fn uniform(root: u64, pos: u64) -> f64 {
    let bits = splitmix64(splitmix64(root) ^ pos) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Generate 64 random bits for an unseeded request (§9.2).
pub fn random_seed_root() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(seq);
    splitmix64(hasher.finish() ^ seq)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extract_gpu_style_topk(logits: &[f32], n: usize, k: usize) -> Vec<(u32, f32)> {
        let mut entries: Vec<(u32, u32, f32)> = logits[..n]
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let key = if v.is_nan() {
                    0u32
                } else {
                    let b = (if v == 0.0 { 0.0f32 } else { v }).to_bits();
                    if (b & 0x8000_0000) != 0 {
                        !b
                    } else {
                        b | 0x8000_0000
                    }
                };
                (key, i as u32, v)
            })
            .collect();
        entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        entries.truncate(k);
        entries.into_iter().map(|(_, id, v)| (id, v)).collect()
    }

    #[test]
    fn try_choose_from_topk_is_bit_exact_to_choose_from_logits() {
        let n = 512usize;
        let mut fast_hits = 0usize;
        for case in 0..300u64 {
            let mut logits = Vec::with_capacity(n + 16);
            for i in 0..(n + 16) {
                let bits = splitmix64(case.wrapping_mul(10_007).wrapping_add(i as u64));
                let v = match i % 29 {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    2 => 0.0f32,
                    3 => -0.0f32,
                    // Inject exact ties on distinct indices.
                    4 | 5 => 1.75f32,
                    _ => (((bits >> 40) as i32 - 8192) as f32) * 0.0025,
                };
                logits.push(v);
            }
            let top32 = extract_gpu_style_topk(&logits, n + 8, 32);
            for &(temp, top_k, top_p, min_p) in &[
                (1.0f32, 20u32, 0.95f32, 0.0f32),
                (0.6, 5, 0.85, 0.05),
                (1.7, 16, 1.0, 0.0),
                (0.0, 20, 0.95, 0.0),
                (1.0, 1, 0.95, 0.0),
                (1.0, 0, 0.95, 0.0),
            ] {
                let params = Params {
                    temperature: temp,
                    top_k,
                    top_p,
                    min_p,
                    ..Params::default()
                };
                let sampler = Sampler::new(params, 9001 + case, n as u32, vec![0, 4, 17]);
                for pos in 0..4u64 {
                    let want = sampler.choose_from_logits(pos, &[1, 2, 3], &logits);
                    if let Some(got) = sampler.try_choose_from_topk(pos, &top32) {
                        assert_eq!(
                            got, want,
                            "case={case} temp={temp} k={top_k} p={top_p} min_p={min_p} pos={pos}"
                        );
                        fast_hits += 1;
                    }
                }
            }
        }
        assert!(
            fast_hits > 3000,
            "fast path must engage on standard top-k cases: {fast_hits}"
        );

        // Boundary tie at rank 32 (`0.0` vs `-0.0` across the cut) must return `None` cleanly.
        let mut tied = vec![-5.0f32; 128];
        for v in &mut tied[10..50] {
            *v = if v.to_bits() & 1 == 0 { 0.0 } else { -0.0 };
        }
        let top32_tied = extract_gpu_style_topk(&tied, 128, 32);
        let s_tied = Sampler::new(
            Params {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..Params::default()
            },
            42,
            128,
            vec![],
        );
        assert_eq!(s_tied.try_choose_from_topk(0, &top32_tied), None);

        // Active repetition penalty or logit_bias must return `None` so full-vocab penalties apply.
        let s_pen = Sampler::new(
            Params {
                temperature: 1.0,
                top_k: 8,
                repetition_penalty: 1.1,
                ..Params::default()
            },
            42,
            128,
            vec![],
        );
        assert_eq!(s_pen.try_choose_from_topk(0, &top32_tied), None);
    }

    fn reference_choose_from_logits(
        sampler: &Sampler,
        pos: u64,
        prior: &[u32],
        logits: &[f32],
    ) -> u32 {
        let vocab_end = (sampler.defined_vocab as usize).min(logits.len());
        let mut scores = logits.to_vec();
        for &(id, bias) in &sampler.params.logit_bias {
            if let Some(slot) = scores.get_mut(id as usize) {
                *slot += bias;
            }
        }
        let rep =
            sampler.params.repetition_penalty != 0.0 && sampler.params.repetition_penalty != 1.0;
        let pres = sampler.params.presence_penalty != 0.0;
        let freq = sampler.params.frequency_penalty != 0.0;
        if (rep || pres || freq) && !prior.is_empty() {
            let mut counts: HashMap<u32, u32> = HashMap::new();
            for &id in prior {
                if (id as usize) < scores.len() {
                    *counts.entry(id).or_insert(0) += 1;
                }
            }
            for (id, c) in counts {
                let s = &mut scores[id as usize];
                if rep {
                    if *s > 0.0 {
                        *s /= sampler.params.repetition_penalty;
                    } else {
                        *s *= sampler.params.repetition_penalty;
                    }
                }
                if pres {
                    *s -= sampler.params.presence_penalty;
                }
                if freq {
                    *s -= sampler.params.frequency_penalty * (c as f32);
                }
            }
        }
        for s in &mut scores[vocab_end..] {
            *s = f32::NEG_INFINITY;
        }
        for &id in &sampler.masked_ids {
            if let Some(slot) = scores.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
        if sampler.is_greedy_mode() {
            return argmax_lowest_id(&scores, vocab_end, &sampler.masked_ids);
        }
        let temp = sampler.params.temperature as f64;
        let candidates: Vec<(u32, f64)> = scores
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| {
                if s.is_nan() || s == f32::NEG_INFINITY {
                    None
                } else {
                    Some((i as u32, (s as f64) / temp))
                }
            })
            .collect();
        sampler.choose_from_candidates(pos, candidates, vocab_end)
    }

    #[test]
    fn top_k_zero_fast_paths_are_bit_exact_to_full_vocab_reference() {
        let n = 2_048usize;
        let mut gpu_topk_hits = 0usize;
        for case in 0..120u64 {
            let peaked = case % 2 == 0;
            let mut logits = Vec::with_capacity(n + 8);
            for i in 0..(n + 8) {
                let bits = splitmix64(case.wrapping_mul(31_337).wrapping_add(i as u64));
                let v = if i % 97 == 0 {
                    f32::NAN
                } else if i % 89 == 0 {
                    f32::NEG_INFINITY
                } else if peaked && i < 6 {
                    // Realistic sharp head (e.g. code/syntax token): gap ~16..20 over tail.
                    19.0 - (i as f32) * 1.1 + (((bits >> 52) as f32) * 0.0002)
                } else {
                    // Background vocabulary noise centered near 0.
                    (((bits >> 40) as i32 - 8192) as f32) * 0.0004
                };
                logits.push(v);
            }
            let top32 = extract_gpu_style_topk(&logits, n + 8, 32);

            for &(temp, top_p, min_p, rep) in &[
                (1.0f32, 0.95f32, 0.0f32, 1.0f32),
                (0.7, 0.90, 0.05, 1.0),
                (1.2, 0.99, 0.0, 1.0),
                (1.0, 1.0, 0.0, 1.0),
                (1.0, 0.95, 0.0, 1.15),
            ] {
                let params = Params {
                    temperature: temp,
                    top_k: 0,
                    top_p,
                    min_p,
                    repetition_penalty: rep,
                    ..Params::default()
                };
                let sampler = Sampler::new(params, 77_000 + case, n as u32, vec![1, 5, 19]);
                let prior = [2u32, 3, 2, 11];
                for pos in 0..4u64 {
                    let want = reference_choose_from_logits(&sampler, pos, &prior, &logits);
                    let got_host = sampler.choose_from_logits(pos, &prior, &logits);
                    assert_eq!(
                        got_host, want,
                        "host fast path mismatch case={case} temp={temp} top_p={top_p} min_p={min_p} rep={rep} pos={pos}"
                    );
                    if let Some(got_topk) = sampler.try_choose_from_topk(pos, &top32) {
                        assert_eq!(
                            got_topk, want,
                            "gpu top32 fast path mismatch case={case} temp={temp} top_p={top_p} min_p={min_p} pos={pos}"
                        );
                        gpu_topk_hits += 1;
                    }
                }
            }
        }
        assert!(
            gpu_topk_hits > 300,
            "GPU top32 fast path must engage on peaked top_k=0 top_p<1 distributions: {gpu_topk_hits}"
        );
    }

    #[test]
    fn verify_lossless_children_matches_exact_target_distribution() {
        // Target distribution `p` over 6 tokens (including token 40 which has ZERO drafter mass!)
        let target: Vec<(u32, f64)> = vec![
            (10, 0.30),
            (20, 0.25),
            (30, 0.20),
            (40, 0.12),
            (50, 0.08),
            (60, 0.05),
        ];
        // Deliberately mismatched & rank-swapped drafter distribution `q_0` (token 40 missing!).
        let base_q: Vec<(u32, f64)> =
            vec![(20, 0.34), (10, 0.22), (60, 0.18), (30, 0.16), (50, 0.10)];

        let params = Params {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            ..Params::default()
        };
        let sampler =
            Sampler::new(params, 0xDEAD_BEEF_1234_5678, 100, vec![]).with_lossless_spec(true);
        assert!(sampler.use_lossless_spec());

        let trials = 200_000usize;
        let mut counts = [0usize; 6];
        let mut accepted = 0usize;

        for t in 0..trials {
            // Sample 3 distinct children without replacement from `base_q` using independent RNG.
            let mut rem = base_q.clone();
            let mut qs: Vec<Vec<(u32, f64)>> = Vec::with_capacity(3);
            let mut cids: Vec<u32> = Vec::with_capacity(3);
            for j in 0..3u64 {
                let mass: f64 = rem.iter().map(|&(_, p)| p).sum();
                let q_j: Vec<(u32, f64)> = rem.iter().map(|&(id, p)| (id, p / mass)).collect();
                let u = uniform(0x1122_3344_5566_7788, (t as u64) * 8 + j);
                let mut cum = 0.0;
                let mut pick = q_j.len() - 1;
                for (idx, &(_, p)) in q_j.iter().enumerate() {
                    cum += p;
                    if cum > u {
                        pick = idx;
                        break;
                    }
                }
                let (cid, _) = rem.remove(pick);
                cids.push(cid);
                qs.push(q_j);
            }
            let children: Vec<(u32, &[(u32, f64)])> = cids
                .iter()
                .zip(qs.iter())
                .map(|(&cid, q)| (cid, q.as_slice()))
                .collect();

            let (matched, out_id) = sampler.verify_lossless_children(t as u64, &target, &children);
            if matched.is_some() {
                accepted += 1;
            }
            let slot = target
                .iter()
                .position(|&(id, _)| id == out_id)
                .expect("output token must belong to target support");
            counts[slot] += 1;
        }

        let accept_rate = accepted as f64 / trials as f64;
        assert!(
            accept_rate > 0.80,
            "multi-branch lossless acceptance must exceed 80% even with rank-swapped drafter: {accept_rate:.4}"
        );
        for (i, &(id, want_p)) in target.iter().enumerate() {
            let got_p = counts[i] as f64 / trials as f64;
            let err = (got_p - want_p).abs();
            assert!(
                err < 0.004,
                "token {id}: empirical={got_p:.5} want={want_p:.5} err={err:.5}"
            );
        }
    }

    fn normalize_probs(pairs: &[(u32, f64)]) -> Vec<(u32, f64)> {
        let sum: f64 = pairs.iter().map(|&(_, p)| p).sum();
        assert!(sum > 0.0);
        pairs.iter().map(|&(id, p)| (id, p / sum)).collect()
    }

    fn sample_from_dist_u(dist: &[(u32, f64)], u: f64) -> u32 {
        let mut cum = 0.0_f64;
        for &(id, p) in dist {
            cum += p;
            if cum > u {
                return id;
            }
        }
        dist.last().map_or(0, |&(id, _)| id)
    }

    fn assert_chi2_and_tv(counts: &[usize], probs: &[f64], trials: usize, label: &str) {
        assert_eq!(counts.len(), probs.len());
        let mut tv = 0.0_f64;
        let mut chi2 = 0.0_f64;
        let mut df = 0usize;
        let mut tail_obs = 0usize;
        let mut tail_exp = 0.0_f64;

        for (&obs, &p) in counts.iter().zip(probs.iter()) {
            let emp = obs as f64 / trials as f64;
            tv += (emp - p).abs();
            let exp = p * trials as f64;
            if exp >= 25.0 {
                let d = obs as f64 - exp;
                chi2 += (d * d) / exp;
                df += 1;
            } else {
                tail_obs += obs;
                tail_exp += exp;
            }
        }
        tv *= 0.5;
        if tail_exp >= 25.0 {
            let d = tail_obs as f64 - tail_exp;
            chi2 += (d * d) / tail_exp;
            df += 1;
        }
        let eff_df = df.saturating_sub(1).max(1);
        let limit = eff_df as f64 + 5.5 * (2.0 * eff_df as f64).sqrt();
        // Expected finite-sample TV fluctuation across K active bins in N trials is ~sqrt(K / (2*pi*N)).
        let active_bins = probs.iter().filter(|&&p| p > 0.0).count().max(1);
        let tv_limit = (0.005_f64).max(2.5 * (active_bins as f64 / trials as f64).sqrt());
        assert!(
            tv < tv_limit,
            "{label}: TV distance too high: tv={tv:.6} limit={tv_limit:.6}"
        );
        assert!(
            chi2 <= limit,
            "{label}: chi2={chi2:.2} exceeded limit={limit:.2} (df={eff_df}, tv={tv:.6})"
        );
    }

    #[test]
    fn verify_lossless_block_exact_enumeration_v4_len3() {
        // V = 4, block length gamma = 3 -> 4^3 = 64 draft sequences + bonus/recovery -> 256 4-tuples.
        // Context-dependent target p1, p2(.|y1), p3(.|y1,y2), p4(.|y1,y2,y3) and context-dependent
        // proposal q1, q2(.|x1), q3(.|x1,x2), including p < q rescued by p > q and q == 0 with p > 0.
        let p1 = normalize_probs(&[(0, 0.25), (1, 0.35), (2, 0.15), (3, 0.25)]);
        let p2_for = |y1: u32| -> Vec<(u32, f64)> {
            let base = match y1 {
                0 => [(0, 0.10), (1, 0.55), (2, 0.20), (3, 0.15)],
                1 => [(0, 0.40), (1, 0.10), (2, 0.30), (3, 0.20)],
                2 => [(0, 0.20), (1, 0.25), (2, 0.15), (3, 0.40)],
                _ => [(0, 0.35), (1, 0.20), (2, 0.35), (3, 0.10)],
            };
            normalize_probs(&base)
        };
        let p3_for = |y1: u32, y2: u32| -> Vec<(u32, f64)> {
            let a = (y1 as usize * 4 + y2 as usize) % 5;
            let base = [
                (0, 0.15 + 0.05 * a as f64),
                (1, 0.30 - 0.03 * a as f64),
                (2, 0.25 + 0.02 * ((a + 1) % 3) as f64),
                (3, 0.30 - 0.02 * a as f64),
            ];
            normalize_probs(&base)
        };
        let p4_for = |y1: u32, y2: u32, y3: u32| -> Vec<(u32, f64)> {
            let h = ((y1 * 7 + y2 * 13 + y3 * 19) % 4) as f64;
            let base = [
                (0, 0.18 + 0.04 * h),
                (1, 0.32 - 0.03 * h),
                (2, 0.22 + 0.02 * (3.0 - h)),
                (3, 0.28 - 0.01 * h),
            ];
            normalize_probs(&base)
        };

        let q1 = normalize_probs(&[(0, 0.50), (1, 0.20), (2, 0.20), (3, 0.10)]);
        let q2_for = |x1: u32| -> Vec<(u32, f64)> {
            let base = match x1 {
                0 => [(0, 0.30), (1, 0.25), (2, 0.30), (3, 0.15)],
                1 => [(0, 0.15), (1, 0.45), (2, 0.20), (3, 0.20)],
                2 => [(0, 0.40), (1, 0.10), (2, 0.30), (3, 0.20)],
                _ => [(0, 0.20), (1, 0.35), (2, 0.15), (3, 0.30)],
            };
            normalize_probs(&base)
        };
        let q3_for = |x1: u32, x2: u32| -> Vec<(u32, f64)> {
            // Deliberately give token 0 zero drafter mass when (x1, x2) == (0, 1).
            if x1 == 0 && x2 == 1 {
                vec![(1, 0.40), (2, 0.35), (3, 0.25)]
            } else {
                let s = ((x1 + x2) % 3) as f64;
                normalize_probs(&[
                    (0, 0.25 + 0.05 * s),
                    (1, 0.30 - 0.04 * s),
                    (2, 0.25),
                    (3, 0.20 - 0.01 * s),
                ])
            }
        };

        let sampler = Sampler::new(Params::default(), 42, 4, vec![]).with_lossless_spec(true);
        let mut p_bv_len3 = vec![0.0_f64; 64];
        let mut p_bv_len4 = vec![0.0_f64; 256];

        // Exact enumeration over all 4^3 = 64 draft chains and all exact acceptance/rejection cells.
        for x1 in 0..4u32 {
            let q1_x = lookup_prob(&q1, x1);
            let p2 = p2_for(x1);
            let q2 = q2_for(x1);
            let r1 = (lookup_prob(&p1, x1) / q1_x).min(1.0);

            for x2 in 0..4u32 {
                let q2_x = lookup_prob(&q2, x2);
                let p3 = p3_for(x1, x2);
                let q3 = q3_for(x1, x2);
                let r2 = (r1 * (lookup_prob(&p2, x2) / q2_x)).min(1.0);

                for x3 in 0..4u32 {
                    let q3_x = lookup_prob(&q3, x3);
                    let w_draft = q1_x * q2_x * q3_x;
                    let r3 = if q3_x > 0.0 {
                        (r2 * (lookup_prob(&p3, x3) / q3_x)).min(1.0)
                    } else {
                        0.0
                    };
                    let z3 = overlap_mass(r2, &p3, &q3);
                    let alpha2 = if 1.0 - z3 > 1e-15 {
                        ((r2 - z3) / (1.0 - z3)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let z2 = overlap_mass(r1, &p2, &q2);
                    let alpha1 = if 1.0 - z2 > 1e-15 {
                        ((r1 - z2) / (1.0 - z2)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };

                    let draft = [x1, x2, x3];
                    let qs = [q1.as_slice(), q2.as_slice(), q3.as_slice()];
                    let ps = [p1.as_slice(), p2.as_slice(), p3.as_slice()];

                    let cells = |t: f64| -> [(f64, f64); 2] {
                        if t <= 0.0 || t >= 1.0 {
                            [(0.5, 1.0), (0.5, 0.0)]
                        } else {
                            [(0.5 * t, t), (0.5 * (1.0 + t), 1.0 - t)]
                        }
                    };
                    for &(u3, w3) in &cells(r3) {
                        if w3 == 0.0 {
                            continue;
                        }
                        for &(u2, w2) in &cells(alpha2) {
                            if w2 == 0.0 {
                                continue;
                            }
                            for &(u1, w1) in &cells(alpha1) {
                                if w1 == 0.0 {
                                    continue;
                                }
                                let w = w_draft * w3 * w2 * w1;
                                let draws = [0.0, u1, u2, u3];
                                let res = sampler.verify_lossless_block_with_draws(
                                    &draft,
                                    &qs,
                                    &ps,
                                    |idx| draws[idx],
                                );
                                match res {
                                    BlockVerifyResult::AcceptAll => {
                                        let idx3 = ((x1 * 16) + (x2 * 4) + x3) as usize;
                                        p_bv_len3[idx3] += w;
                                        let p4 = p4_for(x1, x2, x3);
                                        for &(y4, prob4) in &p4 {
                                            let idx4 = idx3 * 4 + y4 as usize;
                                            p_bv_len4[idx4] += w * prob4;
                                        }
                                    }
                                    BlockVerifyResult::AcceptPrefix {
                                        accepted: 2,
                                        residual,
                                    } => {
                                        for &(y3, prob3) in &residual {
                                            let idx3 = ((x1 * 16) + (x2 * 4) + y3) as usize;
                                            p_bv_len3[idx3] += w * prob3;
                                            let p4 = p4_for(x1, x2, y3);
                                            for &(y4, prob4) in &p4 {
                                                let idx4 = idx3 * 4 + y4 as usize;
                                                p_bv_len4[idx4] += w * prob3 * prob4;
                                            }
                                        }
                                    }
                                    BlockVerifyResult::AcceptPrefix {
                                        accepted: 1,
                                        residual,
                                    } => {
                                        for &(y2, prob2) in &residual {
                                            let p3_y = p3_for(x1, y2);
                                            for &(y3, prob3) in &p3_y {
                                                let idx3 = ((x1 * 16) + (y2 * 4) + y3) as usize;
                                                p_bv_len3[idx3] += w * prob2 * prob3;
                                                let p4 = p4_for(x1, y2, y3);
                                                for &(y4, prob4) in &p4 {
                                                    let idx4 = idx3 * 4 + y4 as usize;
                                                    p_bv_len4[idx4] += w * prob2 * prob3 * prob4;
                                                }
                                            }
                                        }
                                    }
                                    BlockVerifyResult::AcceptPrefix {
                                        accepted: 0,
                                        residual,
                                    } => {
                                        for &(y1, prob1) in &residual {
                                            let p2_y = p2_for(y1);
                                            for &(y2, prob2) in &p2_y {
                                                let p3_y = p3_for(y1, y2);
                                                for &(y3, prob3) in &p3_y {
                                                    let idx3 = ((y1 * 16) + (y2 * 4) + y3) as usize;
                                                    p_bv_len3[idx3] += w * prob1 * prob2 * prob3;
                                                    let p4 = p4_for(y1, y2, y3);
                                                    for &(y4, prob4) in &p4 {
                                                        let idx4 = idx3 * 4 + y4 as usize;
                                                        p_bv_len4[idx4] +=
                                                            w * prob1 * prob2 * prob3 * prob4;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    other => panic!("unexpected result {other:?}"),
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut max_err3 = 0.0_f64;
        let mut max_err4 = 0.0_f64;
        for &(y1, prob1) in &p1 {
            for &(y2, prob2) in &p2_for(y1) {
                for &(y3, prob3) in &p3_for(y1, y2) {
                    let target3 = prob1 * prob2 * prob3;
                    let idx3 = ((y1 * 16) + (y2 * 4) + y3) as usize;
                    max_err3 = max_err3.max((p_bv_len3[idx3] - target3).abs());
                    for &(y4, prob4) in &p4_for(y1, y2, y3) {
                        let target4 = target3 * prob4;
                        let idx4 = idx3 * 4 + y4 as usize;
                        max_err4 = max_err4.max((p_bv_len4[idx4] - target4).abs());
                    }
                }
            }
        }
        assert!(
            max_err3 < 1e-12,
            "64-sequence exact enumeration error {max_err3:.3e} >= 1e-12"
        );
        assert!(
            max_err4 < 1e-12,
            "256-sequence (+ bonus) exact enumeration error {max_err4:.3e} >= 1e-12"
        );
    }

    #[test]
    fn verify_lossless_block_monte_carlo_top_k_zero_and_twenty() {
        const TRIALS: usize = 200_000;

        // Part A: top_k = 0 (`V = 6`, full-vocab `dist_from_logits`, gamma = 3, with sibling fallback).
        {
            let v = 6usize;
            let params = Params {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                ..Params::default()
            };
            let sampler = Sampler::new(params, 0xA1B2_C3D4_E5F6_0718, v as u32, vec![])
                .with_lossless_spec(true);

            let logits_for = |prefix: &[u32]| -> Vec<f32> {
                let h = prefix
                    .iter()
                    .fold(17u32, |acc, &x| acc.wrapping_mul(31).wrapping_add(x + 3));
                (0..v as u32)
                    .map(|id| {
                        let s = ((h.wrapping_add(id * 11)) % 7) as f32;
                        0.45 * s - 0.1 * (id as f32)
                    })
                    .collect()
            };
            let draft_q_for = |prefix: &[u32]| -> Vec<(u32, f64)> {
                let h = prefix
                    .iter()
                    .fold(9u32, |acc, &x| acc.wrapping_mul(19).wrapping_add(x + 5));
                let pairs: Vec<(u32, f64)> = (0..v as u32)
                    .map(|id| {
                        let w = 0.25 + (((h.wrapping_add(id * 7)) % 5) as f64) * 0.2;
                        (id, w)
                    })
                    .collect();
                normalize_probs(&pairs)
            };

            // Precompute exact target distribution over all 6^3 = 216 3-token sequences.
            let p1 = sampler.dist_from_logits(&[], &logits_for(&[]));
            let mut target_probs = vec![0.0_f64; v * v * v];
            for &(y1, pr1) in &p1 {
                let p2 = sampler.dist_from_logits(&[y1], &logits_for(&[y1]));
                for &(y2, pr2) in &p2 {
                    let p3 = sampler.dist_from_logits(&[y1, y2], &logits_for(&[y1, y2]));
                    for &(y3, pr3) in &p3 {
                        target_probs[(y1 as usize) * v * v + (y2 as usize) * v + (y3 as usize)] =
                            pr1 * pr2 * pr3;
                    }
                }
            }

            let mut counts = vec![0usize; v * v * v];
            for t in 0..TRIALS {
                let pos0 = (t as u64) * 4;
                // Sample primary chain of length 3 and 1 sibling at root without replacement.
                let q1_0 = draft_q_for(&[]);
                let u_d1 = uniform(0x1357_2468_ABCD_EF01, pos0);
                let x1 = sample_from_dist_u(&q1_0, u_d1);
                let mut q1_rem: Vec<(u32, f64)> =
                    q1_0.iter().copied().filter(|&(id, _)| id != x1).collect();
                q1_rem = normalize_probs(&q1_rem);
                let u_s1 = uniform(0x1357_2468_ABCD_EF01, pos0 + 1);
                let sib1 = sample_from_dist_u(&q1_rem, u_s1);

                let q2 = draft_q_for(&[x1]);
                let x2 = sample_from_dist_u(&q2, uniform(0x1357_2468_ABCD_EF01, pos0 + 2));
                let q3 = draft_q_for(&[x1, x2]);
                let x3 = sample_from_dist_u(&q3, uniform(0x1357_2468_ABCD_EF01, pos0 + 3));

                let p2 = sampler.dist_from_logits(&[x1], &logits_for(&[x1]));
                let p3 = sampler.dist_from_logits(&[x1, x2], &logits_for(&[x1, x2]));

                let res = sampler.verify_lossless_block(
                    pos0,
                    &[x1, x2, x3],
                    &[&q1_0, &q2, &q3],
                    &[&p1, &p2, &p3],
                );
                let seq = match res {
                    BlockVerifyResult::AcceptAll => [x1, x2, x3],
                    BlockVerifyResult::AcceptPrefix {
                        accepted: 2,
                        residual,
                    } => {
                        let y3 = sampler.sample_from_dist(pos0 + 2, &residual);
                        [x1, x2, y3]
                    }
                    BlockVerifyResult::AcceptPrefix {
                        accepted: 1,
                        residual,
                    } => {
                        let y2 = sampler.sample_from_dist(pos0 + 1, &residual);
                        let p3_y = sampler.dist_from_logits(&[x1, y2], &logits_for(&[x1, y2]));
                        let y3 = sampler.sample_from_dist(pos0 + 2, &p3_y);
                        [x1, y2, y3]
                    }
                    BlockVerifyResult::AcceptPrefix {
                        accepted: 0,
                        residual,
                    } => {
                        // Exercise tree sibling integration at root (`children[1..] = [(sib1, q1_rem)]`).
                        let (_, y1) =
                            sampler.verify_lossless_children(pos0, &residual, &[(sib1, &q1_rem)]);
                        let p2_y = sampler.dist_from_logits(&[y1], &logits_for(&[y1]));
                        let y2 = sampler.sample_from_dist(pos0 + 1, &p2_y);
                        let p3_y = sampler.dist_from_logits(&[y1, y2], &logits_for(&[y1, y2]));
                        let y3 = sampler.sample_from_dist(pos0 + 2, &p3_y);
                        [y1, y2, y3]
                    }
                    other => panic!("unexpected block result: {other:?}"),
                };
                let idx = (seq[0] as usize) * v * v + (seq[1] as usize) * v + (seq[2] as usize);
                counts[idx] += 1;
            }
            assert_chi2_and_tv(&counts, &target_probs, TRIALS, "top_k=0 200K MC");
        }

        // Part B: top_k = 20 (`V = 24`, GPU topk path `try_dist_from_topk`, gamma = 3).
        {
            let v = 24usize;
            let params = Params {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..Params::default()
            };
            let sampler = Sampler::new(params, 0x9E37_79B9_7F4A_7C15, v as u32, vec![])
                .with_lossless_spec(true);

            let topk_for = |prefix: &[u32]| -> Vec<(u32, f32)> {
                let h = prefix
                    .iter()
                    .fold(29u32, |acc, &x| acc.wrapping_mul(37).wrapping_add(x + 1));
                let mut pairs: Vec<(u32, f32)> = (0..v as u32)
                    .map(|id| {
                        // Ensure a strict gap past rank 20 so `try_dist_from_topk` always hits.
                        let rank_key = (id.wrapping_add(h)) % (v as u32);
                        let logit = if rank_key < 20 {
                            1.5 + 0.12 * (19 - rank_key) as f32
                        } else {
                            -2.0 - 0.5 * (rank_key - 20) as f32
                        };
                        (id, logit)
                    })
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                pairs
            };

            let draft_q_for = |prefix: &[u32]| -> Vec<(u32, f64)> {
                let h = prefix
                    .iter()
                    .fold(13u32, |acc, &x| acc.wrapping_mul(23).wrapping_add(x + 2));
                let pairs: Vec<(u32, f64)> = (0..v as u32)
                    .map(|id| {
                        let w = 0.1 + (((h.wrapping_add(id * 5)) % 9) as f64) * 0.15;
                        (id, w)
                    })
                    .collect();
                normalize_probs(&pairs)
            };

            let p1 = sampler
                .try_dist_from_topk(&topk_for(&[]))
                .expect("top_k=20 with gap must use try_dist_from_topk");
            let mut target_pair = vec![0.0_f64; v * v];
            let mut target_y3 = vec![0.0_f64; v];
            for &(y1, pr1) in &p1 {
                let p2 = sampler.try_dist_from_topk(&topk_for(&[y1])).unwrap();
                for &(y2, pr2) in &p2 {
                    target_pair[(y1 as usize) * v + (y2 as usize)] = pr1 * pr2;
                    let p3 = sampler.try_dist_from_topk(&topk_for(&[y1, y2])).unwrap();
                    for &(y3, pr3) in &p3 {
                        target_y3[y3 as usize] += pr1 * pr2 * pr3;
                    }
                }
            }

            let mut pair_counts = vec![0usize; v * v];
            let mut y3_counts = vec![0usize; v];
            for t in 0..TRIALS {
                let pos0 = (t as u64) * 4;
                let q1 = draft_q_for(&[]);
                let x1 = sample_from_dist_u(&q1, uniform(0x55AA_33CC_77EE_1199, pos0));
                let q2 = draft_q_for(&[x1]);
                let x2 = sample_from_dist_u(&q2, uniform(0x55AA_33CC_77EE_1199, pos0 + 1));
                let q3 = draft_q_for(&[x1, x2]);
                let x3 = sample_from_dist_u(&q3, uniform(0x55AA_33CC_77EE_1199, pos0 + 2));

                let p2 = sampler.try_dist_from_topk(&topk_for(&[x1])).unwrap();
                let p3 = sampler.try_dist_from_topk(&topk_for(&[x1, x2])).unwrap();

                let res = sampler.verify_lossless_block(
                    pos0,
                    &[x1, x2, x3],
                    &[&q1, &q2, &q3],
                    &[&p1, &p2, &p3],
                );
                let seq = match res {
                    BlockVerifyResult::AcceptAll => [x1, x2, x3],
                    BlockVerifyResult::AcceptPrefix {
                        accepted: 2,
                        residual,
                    } => [x1, x2, sampler.sample_from_dist(pos0 + 2, &residual)],
                    BlockVerifyResult::AcceptPrefix {
                        accepted: 1,
                        residual,
                    } => {
                        let y2 = sampler.sample_from_dist(pos0 + 1, &residual);
                        let p3_y = sampler.try_dist_from_topk(&topk_for(&[x1, y2])).unwrap();
                        [x1, y2, sampler.sample_from_dist(pos0 + 2, &p3_y)]
                    }
                    BlockVerifyResult::AcceptPrefix {
                        accepted: 0,
                        residual,
                    } => {
                        let y1 = sampler.sample_from_dist(pos0, &residual);
                        let p2_y = sampler.try_dist_from_topk(&topk_for(&[y1])).unwrap();
                        let y2 = sampler.sample_from_dist(pos0 + 1, &p2_y);
                        let p3_y = sampler.try_dist_from_topk(&topk_for(&[y1, y2])).unwrap();
                        [y1, y2, sampler.sample_from_dist(pos0 + 2, &p3_y)]
                    }
                    other => panic!("unexpected block result: {other:?}"),
                };
                pair_counts[(seq[0] as usize) * v + (seq[1] as usize)] += 1;
                y3_counts[seq[2] as usize] += 1;
            }
            assert_chi2_and_tv(
                &pair_counts,
                &target_pair,
                TRIALS,
                "top_k=20 (y1,y2) 200K MC",
            );
            assert_chi2_and_tv(&y3_counts, &target_y3, TRIALS, "top_k=20 y3 200K MC");
        }
    }

    #[test]
    fn verify_lossless_block_acceptance_lift_when_p1_lt_q1_rescued_by_p2_gt_q2() {
        // Construct a scenario where step 1 has p_1(0) < q_1(0) (0.30 vs 0.60, so tokenwise
        // rejects 50% of step-1 drafts), followed by p_2(1 | 0) > q_2(1 | 0) (0.75 vs 0.30,
        // ratio 2.5 -> r_2 = min(1, 0.5 * 2.5) = 1.0) which rescues step 1 in Block Verification!
        let p1 = vec![(0, 0.30), (1, 0.40), (2, 0.20), (3, 0.10)];
        let q1 = vec![(0, 0.60), (1, 0.20), (2, 0.10), (3, 0.10)];

        let p2_for = |x1: u32| -> Vec<(u32, f64)> {
            if x1 == 0 {
                vec![(0, 0.10), (1, 0.75), (2, 0.10), (3, 0.05)]
            } else {
                vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]
            }
        };
        let q2_for = |x1: u32| -> Vec<(u32, f64)> {
            if x1 == 0 {
                vec![(0, 0.30), (1, 0.30), (2, 0.20), (3, 0.20)]
            } else {
                vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]
            }
        };
        let p3_for = |x1: u32, x2: u32| -> Vec<(u32, f64)> {
            if x1 == 0 && x2 == 1 {
                vec![(0, 0.10), (1, 0.10), (2, 0.70), (3, 0.10)]
            } else {
                vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]
            }
        };
        let q3_for = |x1: u32, x2: u32| -> Vec<(u32, f64)> {
            if x1 == 0 && x2 == 1 {
                vec![(0, 0.20), (1, 0.20), (2, 0.40), (3, 0.20)]
            } else {
                vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]
            }
        };

        let sampler = Sampler::new(Params::default(), 0xCAFE_F00D_1234_5678, 4, vec![])
            .with_lossless_spec(true);

        const TRIALS: usize = 50_000;
        let mut acc_bv = 0usize;
        let mut acc_tok = 0usize;
        let mut counts_bv = [0usize; 64];
        let mut counts_tok = [0usize; 64];

        for t in 0..TRIALS {
            let pos0 = (t as u64) * 4;
            let x1 = sample_from_dist_u(&q1, uniform(0x4242_4242, pos0));
            let q2 = q2_for(x1);
            let x2 = sample_from_dist_u(&q2, uniform(0x4242_4242, pos0 + 1));
            let q3 = q3_for(x1, x2);
            let x3 = sample_from_dist_u(&q3, uniform(0x4242_4242, pos0 + 2));

            let p2 = p2_for(x1);
            let p3 = p3_for(x1, x2);

            // 1. Block Verification.
            let bv = sampler.verify_lossless_block(
                pos0,
                &[x1, x2, x3],
                &[&q1, &q2, &q3],
                &[&p1, &p2, &p3],
            );
            let seq_bv = match bv {
                BlockVerifyResult::AcceptAll => {
                    acc_bv += 3;
                    [x1, x2, x3]
                }
                BlockVerifyResult::AcceptPrefix {
                    accepted: 2,
                    residual,
                } => {
                    acc_bv += 2;
                    [x1, x2, sampler.sample_from_dist(pos0 + 2, &residual)]
                }
                BlockVerifyResult::AcceptPrefix {
                    accepted: 1,
                    residual,
                } => {
                    acc_bv += 1;
                    let y2 = sampler.sample_from_dist(pos0 + 1, &residual);
                    let p3_y = p3_for(x1, y2);
                    [x1, y2, sampler.sample_from_dist(pos0 + 2, &p3_y)]
                }
                BlockVerifyResult::AcceptPrefix {
                    accepted: 0,
                    residual,
                } => {
                    let y1 = sampler.sample_from_dist(pos0, &residual);
                    let p2_y = p2_for(y1);
                    let y2 = sampler.sample_from_dist(pos0 + 1, &p2_y);
                    let p3_y = p3_for(y1, y2);
                    [y1, y2, sampler.sample_from_dist(pos0 + 2, &p3_y)]
                }
                other => panic!("unexpected bv {other:?}"),
            };
            counts_bv[(seq_bv[0] * 16 + seq_bv[1] * 4 + seq_bv[2]) as usize] += 1;

            // 2. Tokenwise verification (per-node `verify_lossless_children`).
            let (m1, y1) = sampler.verify_lossless_children(pos0, &p1, &[(x1, &q1)]);
            let seq_tok = if m1.is_some() {
                acc_tok += 1;
                let (m2, y2) = sampler.verify_lossless_children(pos0 + 1, &p2, &[(x2, &q2)]);
                if m2.is_some() {
                    acc_tok += 1;
                    let (m3, y3) = sampler.verify_lossless_children(pos0 + 2, &p3, &[(x3, &q3)]);
                    if m3.is_some() {
                        acc_tok += 1;
                    }
                    [y1, y2, y3]
                } else {
                    let p3_y = p3_for(y1, y2);
                    [y1, y2, sampler.sample_from_dist(pos0 + 2, &p3_y)]
                }
            } else {
                let p2_y = p2_for(y1);
                let y2 = sampler.sample_from_dist(pos0 + 1, &p2_y);
                let p3_y = p3_for(y1, y2);
                [y1, y2, sampler.sample_from_dist(pos0 + 2, &p3_y)]
            };
            counts_tok[(seq_tok[0] * 16 + seq_tok[1] * 4 + seq_tok[2]) as usize] += 1;
        }

        let e_bv = acc_bv as f64 / TRIALS as f64;
        let e_tok = acc_tok as f64 / TRIALS as f64;
        assert!(
            e_bv > e_tok + 0.15,
            "Block Verification must deliver clear acceptance lift when p1<q1 is rescued by p2>q2: e_bv={e_bv:.4} e_tok={e_tok:.4}"
        );

        let mut target_probs = vec![0.0_f64; 64];
        for &(y1, pr1) in &p1 {
            for &(y2, pr2) in &p2_for(y1) {
                for &(y3, pr3) in &p3_for(y1, y2) {
                    target_probs[(y1 * 16 + y2 * 4 + y3) as usize] = pr1 * pr2 * pr3;
                }
            }
        }
        assert_chi2_and_tv(&counts_bv, &target_probs, TRIALS, "lift test BV exactness");
        assert_chi2_and_tv(
            &counts_tok,
            &target_probs,
            TRIALS,
            "lift test tokenwise exactness",
        );
    }

    /// Independent brute-force reference implementation (full O(V) alloc + linear mask scan +
    /// full sort) used to prove 0-mismatch parity of `select_top_k_f32`, `MaskedLookup`,
    /// `argmax_lowest_id_fast`, and `try_top_k_zero_binned_dist`.
    fn reference_dist_and_choose(
        sampler: &Sampler,
        pos: u64,
        prior: &[u32],
        logits: &[f32],
    ) -> (u32, Vec<(u32, f64)>) {
        if logits.is_empty() {
            return (0, vec![(0, 1.0)]);
        }
        let vocab_end = (sampler.defined_vocab as usize).min(logits.len());
        let modified = sampler
            .has_score_mods(prior)
            .then(|| sampler.apply_score_mods(prior, logits, vocab_end));
        let scores = modified.as_deref().unwrap_or(&logits[..vocab_end]);

        if sampler.is_greedy_mode() {
            let id = argmax_lowest_id(scores, vocab_end, &sampler.masked_ids);
            return (id, vec![(id, 1.0)]);
        }

        let temp = sampler.params.temperature as f64;
        let mut candidates: Vec<(u32, f64)> = Vec::new();
        for (i, &s) in scores.iter().take(vocab_end).enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || sampler.masked_ids.contains(&id) {
                continue;
            }
            candidates.push((id, (s as f64) / temp));
        }
        let dist = sampler.dist_from_candidates(candidates.clone(), vocab_end);
        let chosen = sampler.choose_from_candidates(pos, candidates, vocab_end);
        (chosen, dist)
    }

    #[test]
    fn fast_topk_and_masked_lookup_exact_parity_fuzz() {
        let mut rng = 0x5EED_CAFE_1234_ABCD_u64;
        let mut next_u64 = || -> u64 {
            rng = splitmix64(rng.wrapping_add(1));
            rng
        };

        let top_ks = [0u32, 1, 2, 5, 20, 40, 64, 128, 1024, 1500];
        let top_ps = [0.0_f32, 0.5, 0.9, 0.95, 1.0];
        let min_ps = [0.0_f32, 0.02, 0.2];
        let temps = [0.0_f32, 0.3, 0.7, 1.0, 1.5, 2.0];
        let vocabs = [1usize, 7, 15, 16, 17, 31, 32, 33, 127, 257, 1200];

        // 1. Systematic sweep over all key combinations on medium vocabs.
        let mut checked = 0usize;
        for case in 0..400usize {
            let v = vocabs[case % vocabs.len()];
            let top_k = top_ks[(case / 3) % top_ks.len()];
            let top_p = top_ps[(case / 7) % top_ps.len()];
            let min_p = min_ps[(case / 11) % min_ps.len()];
            let temperature = temps[(case / 5) % temps.len()];

            // Mix empty, compact (<256 span bitset), sparse (>256 span binary search), and dup masks.
            let masked_ids: Vec<u32> = match case % 4 {
                0 => vec![],
                1 => {
                    let start = v.saturating_sub(24) as u32;
                    let mut m: Vec<u32> = (start..(v as u32)).step_by(2).collect();
                    if let Some(&first) = m.first() {
                        m.push(first); // duplicate
                    }
                    m.reverse(); // unsorted
                    m
                }
                2 => {
                    let mut m = vec![0];
                    if v > 300 {
                        m.push(13);
                        m.push(299);
                        m.push((v - 1) as u32);
                    }
                    m
                }
                _ => (0..v.min(5) as u32).collect(),
            };

            let mut logits = Vec::with_capacity(v);
            let peaked = case % 2 == 0;
            for _ in 0..v {
                let r = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
                logits.push(if peaked {
                    (r - 0.5) * 6.0
                } else {
                    (r - 0.5) * 20.0
                });
            }
            if peaked && v >= 8 {
                for j in 0..v.min(24) {
                    let idx = (next_u64() as usize) % v;
                    logits[idx] = 20.0 - (j as f32) * 0.4;
                }
            }

            let rep = if case % 9 == 0 {
                1.15
            } else if case % 19 == 0 {
                0.85
            } else {
                1.0
            };
            let pres = if case % 13 == 0 { 0.4 } else { 0.0 };
            let freq = if case % 17 == 0 { 0.15 } else { 0.0 };
            let logit_bias = if case % 23 == 0 && v >= 4 {
                vec![(0, 1.5), ((v - 1) as u32, -2.0)]
            } else {
                vec![]
            };
            let prior: Vec<u32> = (0..v.min(16))
                .map(|_| (next_u64() as u32) % (v as u32))
                .collect();

            let params = Params {
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty: rep,
                presence_penalty: pres,
                frequency_penalty: freq,
                logit_bias,
                ..Params::default()
            };
            let sampler = Sampler::new(params, 0x1000 + case as u64, v as u32, masked_ids);
            let pos = (case as u64) * 3 + 7;

            let got_id = sampler.choose_from_logits(pos, &prior, &logits);
            let got_dist = sampler.dist_from_logits(&prior, &logits);
            let (ref_id, ref_dist) = reference_dist_and_choose(&sampler, pos, &prior, &logits);

            assert_eq!(
                got_id, ref_id,
                "choose mismatch at case={case} v={v} top_k={top_k} top_p={top_p} min_p={min_p} T={temperature}"
            );
            assert_eq!(
                got_dist.len(),
                ref_dist.len(),
                "dist len mismatch at case={case} v={v} top_k={top_k}"
            );
            for (i, (&(gid, gp), &(rid, rp))) in got_dist.iter().zip(ref_dist.iter()).enumerate() {
                assert_eq!(gid, rid, "dist id mismatch at case={case} idx={i}");
                if top_k > 0 {
                    // Single-pass top_k > 0 must be 0-ULP bit-identical!
                    assert_eq!(
                        gp.to_bits(),
                        rp.to_bits(),
                        "top_k>0 dist not bit-exact at case={case} idx={i}: got={gp} ref={rp}"
                    );
                } else {
                    assert!(
                        (gp - rp).abs() <= 1e-13,
                        "top_k==0 dist diff at case={case} idx={i}: got={gp} ref={rp}"
                    );
                }
            }
            checked += 1;
        }
        assert_eq!(checked, 400);
    }

    #[test]
    fn fast_topk_adversarial_ties_negzero_nan_inf() {
        // 1. Exact ties spanning the k-th boundary: lowest IDs must win.
        let mut logits = vec![1.0_f32; 128];
        logits[5] = 5.0;
        logits[100] = 5.0;
        logits[12] = 5.0;
        logits[77] = 5.0;
        // 20 elements tied at 3.0 scattered across chunks and remainder.
        for idx in [2, 16, 17, 31, 32, 48, 63, 64, 79, 80, 95, 96, 111, 112, 127] {
            logits[idx] = 3.0;
        }
        let sampler = Sampler::new(
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 10,
                ..Params::default()
            },
            777,
            128,
            vec![12, 16, 17],
        );
        let (ref_id, ref_dist) = reference_dist_and_choose(&sampler, 3, &[], &logits);
        assert_eq!(sampler.choose_from_logits(3, &[], &logits), ref_id);
        assert_eq!(sampler.dist_from_logits(&[], &logits), ref_dist);

        // 2. `-0.0` vs `+0.0` at the k-th boundary (`+0.0` beats `-0.0` under `total_cmp`).
        let mut zlogits = vec![-1.0_f32; 96];
        for v in zlogits.iter_mut().take(25) {
            *v = -0.0_f32;
        }
        zlogits[40] = 0.0_f32;
        zlogits[75] = 0.0_f32;
        zlogits[95] = 0.0_f32;
        let zsampler = Sampler::new(
            Params {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 20,
                ..Params::default()
            },
            888,
            96,
            vec![1, 40],
        );
        let (ref_id, ref_dist) = reference_dist_and_choose(&zsampler, 5, &[], &zlogits);
        assert_eq!(zsampler.choose_from_logits(5, &[], &zlogits), ref_id);
        let got_dist = zsampler.dist_from_logits(&[], &zlogits);
        assert_eq!(got_dist, ref_dist);
        // Verify id=75 and id=95 (+0.0) are at the very front ahead of -0.0 entries!
        assert_eq!(got_dist[0].0, 75);
        assert_eq!(got_dist[1].0, 95);

        // 3. NaN, -inf, unmasked +inf, masked +inf, subnormals, and < k valid entries.
        let mut edge = vec![f32::NAN; 80];
        edge[0] = f32::INFINITY; // masked +inf
        edge[3] = f32::NEG_INFINITY;
        edge[17] = f32::from_bits(1); // smallest positive subnormal
        edge[18] = -f32::from_bits(1); // largest negative subnormal
        edge[35] = 2.5;
        edge[66] = f32::INFINITY; // unmasked +inf
        edge[79] = f32::INFINITY; // second unmasked +inf
        for &tk in &[0u32, 1, 2, 5, 20] {
            let s = Sampler::new(
                Params {
                    temperature: 0.8,
                    top_p: 0.95,
                    top_k: tk,
                    ..Params::default()
                },
                999,
                80,
                vec![0, 35],
            );
            let (ref_id, ref_dist) = reference_dist_and_choose(&s, 11, &[], &edge);
            assert_eq!(s.choose_from_logits(11, &[], &edge), ref_id);
            assert_eq!(s.dist_from_logits(&[], &edge), ref_dist);
        }

        // 4. All masked or all NaN / -inf.
        let all_nan = vec![f32::NAN; 50];
        let s_all = Sampler::new(
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                ..Params::default()
            },
            101,
            50,
            vec![0, 1, 2],
        );
        let (ref_id, ref_dist) = reference_dist_and_choose(&s_all, 0, &[], &all_nan);
        assert_eq!(s_all.choose_from_logits(0, &[], &all_nan), ref_id);
        assert_eq!(ref_id, 3);
        assert_eq!(s_all.dist_from_logits(&[], &all_nan), ref_dist);

        // 5. All valid elements are +inf (triggers early-exit break in `select_top_k_f32`).
        let all_inf = vec![f32::INFINITY; 64];
        let s_inf = Sampler::new(
            Params {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 12,
                ..Params::default()
            },
            202,
            64,
            vec![0, 5],
        );
        let (ref_id, ref_dist) = reference_dist_and_choose(&s_inf, 2, &[], &all_inf);
        assert_eq!(s_inf.choose_from_logits(2, &[], &all_inf), ref_id);
        assert_eq!(s_inf.dist_from_logits(&[], &all_inf), ref_dist);
    }

    #[test]
    fn fast_topk_speculative_block_verify_parity() {
        let mut rng = 0xD00D_F00D_1357_2468_u64;
        let mut next_u64 = || -> u64 {
            rng = splitmix64(rng.wrapping_add(1));
            rng
        };

        let v = 4099usize; // non-16-aligned realistic slice
        let masked: Vec<u32> = (4060..4090).collect();
        let sampler = Sampler::new(
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                ..Params::default()
            },
            0xBEEF_1234_5678,
            v as u32,
            masked,
        )
        .with_lossless_spec(true);

        let mut target_rows = Vec::new();
        let mut draft_rows = Vec::new();
        for _ in 0..4 {
            let mut t = vec![-3.0_f32; v];
            let mut q = vec![-3.0_f32; v];
            for j in 0..32usize {
                let idx = ((next_u64() as usize) % (v - 64)) + 10;
                t[idx] = 15.0 - (j as f32) * 0.4;
                q[idx] = 14.5 - (j as f32) * 0.45;
            }
            target_rows.push(t);
            draft_rows.push(q);
        }

        let fast_ps: Vec<Vec<(u32, f64)>> = target_rows
            .iter()
            .map(|r| sampler.dist_from_logits(&[], r))
            .collect();
        let ref_ps: Vec<Vec<(u32, f64)>> = target_rows
            .iter()
            .map(|r| reference_dist_and_choose(&sampler, 0, &[], r).1)
            .collect();
        let fast_qs: Vec<Vec<(u32, f64)>> = draft_rows
            .iter()
            .map(|r| sampler.dist_from_logits(&[], r))
            .collect();
        let ref_qs: Vec<Vec<(u32, f64)>> = draft_rows
            .iter()
            .map(|r| reference_dist_and_choose(&sampler, 0, &[], r).1)
            .collect();

        assert_eq!(fast_ps, ref_ps, "target dist must be bit-identical");
        assert_eq!(fast_qs, ref_qs, "proposal dist must be bit-identical");

        let draft_ids: Vec<u32> = fast_qs.iter().map(|q| q[0].0).collect();
        let fp_refs: Vec<&[(u32, f64)]> = fast_ps.iter().map(|d| d.as_slice()).collect();
        let rp_refs: Vec<&[(u32, f64)]> = ref_ps.iter().map(|d| d.as_slice()).collect();
        let fq_refs: Vec<&[(u32, f64)]> = fast_qs.iter().map(|d| d.as_slice()).collect();
        let rq_refs: Vec<&[(u32, f64)]> = ref_qs.iter().map(|d| d.as_slice()).collect();

        for pos0 in 0..32u64 {
            assert_eq!(
                sampler.verify_lossless_block(pos0, &draft_ids, &fq_refs, &fp_refs),
                sampler.verify_lossless_block(pos0, &draft_ids, &rq_refs, &rp_refs),
                "verify_lossless_block must match bit-for-bit at pos0={pos0}"
            );
        }
    }
}
