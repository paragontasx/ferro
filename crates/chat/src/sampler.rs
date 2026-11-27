//! Deterministic host sampler and plain-greedy rule.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::Params;

/// Pure deterministic host sampler (§9.1–§9.2, E4-D9, E4-D10).
#[derive(Clone, Debug)]
pub struct Sampler {
    params: Params,
    seed_root: u64,
    defined_vocab: u32,
    masked_ids: Vec<u32>,
    lossless_spec: bool,
}

impl Sampler {
    /// Construct a sampler for a single request.
    ///
    /// Defaults to `lossless_spec = false` so seeded requests and direct unit/exactness tests stay
    /// 0-ULP seed-exact (`EI-D8`). Call [`Self::with_lossless_spec`] for unseeded stochastic
    /// requests that want exact lossless speculative rejection sampling.
    pub fn new(params: Params, seed_root: u64, defined_vocab: u32, masked_ids: Vec<u32>) -> Self {
        Self {
            params,
            seed_root,
            defined_vocab,
            masked_ids,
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
            return argmax_lowest_id(scores, vocab_end, &self.masked_ids);
        }

        // Fast exact path for `top_k == 0` on large vocabularies: compute `max_s` and exact
        // `sum_w` in two linear passes while collecting only high-mass candidates (`s >= max_s - 14`)
        // instead of allocating and sorting all 200K+ vocabulary rows. Falls back to full sort
        // whenever the filtered head does not prove exact coverage of `top_p` / `min_p` / `u`.
        if self.params.top_k == 0
            && let Some(id) = self.try_choose_top_k_zero_fast(pos, scores, vocab_end)
        {
            return id;
        }

        // General path: collect valid unmasked scaled scores, truncate to top_k, sort, softmax.
        let temp = self.params.temperature as f64;
        let has_masks = !self.masked_ids.is_empty();
        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(scores.len());
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || (has_masks && self.masked_ids.contains(&id))
            {
                continue;
            }
            candidates.push((id, (s as f64) / temp));
        }

        self.choose_from_candidates(pos, candidates, vocab_end)
    }

    /// Exact fast path for `top_k == 0` over host `scores[..vocab_end]`, avoiding O(V log V) sort
    /// across the full vocabulary. Returns `None` only on rare flat/infinite distributions so the
    /// caller falls back to full sort.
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
        let has_masks = !self.masked_ids.is_empty();

        // Pass 1: find maximum unmasked finite/>-inf scaled score.
        let mut max_s = f64::NEG_INFINITY;
        let mut any_valid = false;
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || (has_masks && self.masked_ids.contains(&id))
            {
                continue;
            }
            if !s.is_finite() {
                return None;
            }
            let scaled = (s as f64) / temp;
            if !any_valid || scaled > max_s {
                max_s = scaled;
                any_valid = true;
            }
        }
        if !any_valid {
            return Some(first_unmasked_id(vocab_end, &self.masked_ids));
        }

        // Pass 2: collect only candidates within `HEAD_CUTOFF` nats of `max_s`, while summing the
        // exact tail weight down to `TAIL_CUTOFF` (below which `exp(-45) < 3e-20`, < 1 ULP even
        // summed across 200K tokens).
        const HEAD_CUTOFF: f64 = 14.0;
        const TAIL_CUTOFF: f64 = 45.0;
        let head_thresh = max_s - HEAD_CUTOFF;
        let tail_thresh = max_s - TAIL_CUTOFF;

        let mut head: Vec<(u32, f64, f64)> = Vec::with_capacity(256);
        let mut tail_w = 0.0_f64;
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || (has_masks && self.masked_ids.contains(&id))
            {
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

    /// Exact fast path over precomputed GPU top-K `(token_id, logit)` pairs (`0..vocab_rows`, ordered
    /// descending by logit).
    ///
    /// Supports:
    /// - Non-plain greedy (`temperature == 0 || top_k == 1 || top_p == 0` with `masked_ids`),
    /// - Sampled `top_k > 0` with strict gap at the `top_k` boundary,
    /// - Sampled `top_k == 0, top_p < 1.0` whenever the omitted-tail upper bound proves the exact
    ///   same `top_p` (and `min_p`) support strictly inside `top_pairs`.
    ///
    /// Returns `Some(token_id)` **only** when mathematically guaranteed bit-identical to
    /// [`Self::choose_from_logits`] over the full vocabulary; otherwise returns `None`.
    pub fn try_choose_from_topk(&self, pos: u64, top_pairs: &[(u32, f32)]) -> Option<u32> {
        let (probs, exact_sum_w) = self.try_dist_from_topk_inner(top_pairs)?;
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
        self.try_dist_from_topk_inner(top_pairs).map(|(d, _)| d)
    }

    fn try_dist_from_topk_inner(
        &self,
        top_pairs: &[(u32, f32)],
    ) -> Option<(Vec<(u32, f64)>, bool)> {
        if top_pairs.is_empty()
            || !self.params.logit_bias.is_empty()
            || (self.params.repetition_penalty != 0.0 && self.params.repetition_penalty != 1.0)
            || self.params.presence_penalty != 0.0
            || self.params.frequency_penalty != 0.0
        {
            return None;
        }
        let vocab_end = self.defined_vocab as usize;
        let exhaustive = top_pairs.len() >= vocab_end;

        // Greedy (`temperature == 0 || top_k == 1 || top_p == 0`):
        if self.is_greedy_mode() {
            let mut best_id: Option<u32> = None;
            let mut best_val = f32::NEG_INFINITY;
            for &(id, s) in top_pairs {
                if id >= self.defined_vocab
                    || self.masked_ids.contains(&id)
                    || s.is_nan()
                    || s == f32::NEG_INFINITY
                {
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
                return Some((vec![(id, 1.0)], true));
            }
            if exhaustive {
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

        let mut valid: Vec<(u32, f32)> = Vec::with_capacity(top_pairs.len());
        for &(id, s) in top_pairs {
            if id >= self.defined_vocab
                || self.masked_ids.contains(&id)
                || s.is_nan()
                || s == f32::NEG_INFINITY
            {
                continue;
            }
            if !s.is_finite() {
                return None;
            }
            valid.push((id, s));
        }

        let k = self.params.top_k as usize;
        if k > 0 {
            if !exhaustive {
                if valid.len() <= k {
                    return None;
                }
                let boundary = valid[k - 1].1;
                let tail = valid[valid.len() - 1].1;
                if boundary <= tail {
                    return None;
                }
            }
            let temp = self.params.temperature as f64;
            let candidates: Vec<(u32, f64)> = valid
                .into_iter()
                .map(|(id, s)| (id, (s as f64) / temp))
                .collect();
            return Some((self.dist_from_candidates(candidates, vocab_end), true));
        }

        // Sampled `top_k == 0` with `top_p < 1.0`: use the exact temperature-aware tail upper bound
        // from the last entry of `top_pairs` to prove the exact `top_p` (and `min_p`) support sits
        // strictly inside `valid`.
        if self.params.top_p >= 1.0 {
            if !exhaustive {
                return None;
            }
            let temp = self.params.temperature as f64;
            let candidates: Vec<(u32, f64)> = valid
                .into_iter()
                .map(|(id, s)| (id, (s as f64) / temp))
                .collect();
            return Some((self.dist_from_candidates(candidates, vocab_end), true));
        }

        if valid.is_empty() {
            return exhaustive.then(|| {
                (
                    vec![(first_unmasked_id(vocab_end, &self.masked_ids), 1.0)],
                    true,
                )
            });
        }

        let temp = self.params.temperature as f64;
        let mut scored: Vec<(u32, f64)> = valid
            .into_iter()
            .map(|(id, s)| (id, (s as f64) / temp))
            .collect();
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let max_s = scored[0].1;
        let mut ws: Vec<(u32, f64, f64)> = Vec::with_capacity(scored.len());
        let mut top_sum = 0.0_f64;
        for &(id, s) in &scored {
            let w = (s - max_s).exp();
            top_sum += w;
            ws.push((id, s, w));
        }

        let (s_bound, tail_upper) = if exhaustive {
            (f64::NEG_INFINITY, 0.0)
        } else {
            let raw_tail = top_pairs.last().expect("non-empty checked").1;
            if raw_tail.is_nan() || raw_tail == f32::NEG_INFINITY {
                (f64::NEG_INFINITY, 0.0)
            } else if !raw_tail.is_finite() {
                return None;
            } else {
                let sb = (raw_tail as f64) / temp;
                let n_rem = vocab_end.saturating_sub(ws.len());
                (sb, (n_rem as f64) * (sb - max_s).exp())
            }
        };

        let sum_lo = top_sum;
        let sum_hi = top_sum + tail_upper;
        let top_p = self.params.top_p as f64;
        const EPS: f64 = 1e-9;

        // Find `keep` strictly inside `ws` that is invariant across all `sum_w in [sum_lo, sum_hi]`:
        // - For every `m < keep` (`m >= 1`): `cum_w(m) / sum_lo < top_p - EPS`
        // - At `m = keep`: `cum_w(keep) / sum_hi >= top_p + EPS`
        // - If `!exhaustive`: `ws[keep - 1].1 > s_bound` (strict gap above all omitted tokens)
        let mut cum_w = 0.0_f64;
        let mut keep_opt: Option<usize> = None;
        for (i, &(_, s, w)) in ws.iter().enumerate() {
            if i > 0 && (cum_w / sum_lo) >= top_p - EPS {
                // Previous prefix might already have stopped at `sum_lo` but did not prove stop
                // at `sum_hi` -> ambiguous across tail bound, fall back to full logits.
                return None;
            }
            cum_w += w;
            if (cum_w / sum_hi) >= top_p + EPS {
                if !exhaustive && s <= s_bound {
                    return None;
                }
                keep_opt = Some(i + 1);
                break;
            }
        }
        let mut keep = keep_opt?;

        if self.params.min_p > 0.0 {
            let min_p = self.params.min_p as f64;
            let mut keep_mp = 1usize;
            for (i, &(_, _, w)) in ws[..keep].iter().enumerate().skip(1) {
                if (w - min_p).abs() <= 1e-9 {
                    return None;
                }
                if w >= min_p {
                    keep_mp = i + 1;
                } else {
                    break;
                }
            }
            keep = keep_mp;
        }

        let kept_sum: f64 = ws[..keep].iter().map(|&(_, _, w)| w).sum();
        if !(kept_sum > 0.0 && kept_sum.is_finite()) {
            return None;
        }
        let probs: Vec<(u32, f64)> = ws[..keep]
            .iter()
            .map(|&(id, _, w)| (id, w / kept_sum))
            .collect();
        Some((probs, exhaustive))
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
            return vec![(argmax_lowest_id(scores, vocab_end, &self.masked_ids), 1.0)];
        }

        if self.params.top_k == 0
            && (self.params.top_p < 1.0 || self.params.min_p > 0.0)
            && let Some(dist) = self.try_dist_top_k_zero_fast(scores, vocab_end)
        {
            return dist;
        }

        let temp = self.params.temperature as f64;
        let has_masks = !self.masked_ids.is_empty();
        let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(scores.len());
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || (has_masks && self.masked_ids.contains(&id))
            {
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
        let has_masks = !self.masked_ids.is_empty();

        let mut max_s = f64::NEG_INFINITY;
        let mut any_valid = false;
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || (has_masks && self.masked_ids.contains(&id))
            {
                continue;
            }
            if !s.is_finite() {
                return None;
            }
            let scaled = (s as f64) / temp;
            if !any_valid || scaled > max_s {
                max_s = scaled;
                any_valid = true;
            }
        }
        if !any_valid {
            return Some(vec![(first_unmasked_id(vocab_end, &self.masked_ids), 1.0)]);
        }

        const HEAD_CUTOFF: f64 = 14.0;
        const TAIL_CUTOFF: f64 = 45.0;
        let head_thresh = max_s - HEAD_CUTOFF;
        let tail_thresh = max_s - TAIL_CUTOFF;

        let mut head: Vec<(u32, f64, f64)> = Vec::with_capacity(256);
        let mut tail_w = 0.0_f64;
        for (i, &s) in scores.iter().enumerate() {
            let id = i as u32;
            if s.is_nan() || s == f32::NEG_INFINITY || (has_masks && self.masked_ids.contains(&id))
            {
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
            let p_c = rem
                .iter()
                .find(|&&(id, _)| id == cand_id)
                .map_or(0.0, |&(_, p)| p);
            let q_c = q_j
                .iter()
                .find(|&&(id, _)| id == cand_id)
                .map_or(0.0, |&(_, q)| q);

            let accept_p = if q_c > 0.0 { (p_c / q_c).min(1.0) } else { 0.0 };

            let u_acc = uniform(accept_root, pos.wrapping_mul(32).wrapping_add(j as u64));
            if accept_p >= 1.0 || u_acc < accept_p {
                return (Some(j), cand_id);
            }

            // Rejected: exact residual `p_next(x) = norm(max(0, rem(x) - q_j(x)))`.
            let mut new_sum = 0.0_f64;
            for (id, p) in &mut rem {
                let qx = q_j
                    .iter()
                    .find(|&&(qid, _)| qid == *id)
                    .map_or(0.0, |&(_, q)| q);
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

        let u_res = uniform(self.seed_root, pos);
        let mut cum = 0.0_f64;
        for &(id, p) in &rem {
            cum += p;
            if cum > u_res {
                return (None, id);
            }
        }
        let fallback = rem
            .last()
            .or_else(|| target.last())
            .map_or(0, |&(id, _)| id);
        (None, fallback)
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
}
