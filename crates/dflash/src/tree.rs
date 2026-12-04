//! Cost-aware best-first speculative tree selector with prompt-lookup merging and target-RNG
//! coupling.
//!
//! Given a DFlash2 [`DraftLattice`] (`m` slots × `k` conditional candidates) and/or a
//! [`LookupProposal`], builds a `1..=16`-node [`DraftTree`] in topological DFS preorder (highest
//! reach-probability spine at rows `0, 1, 2, ...` so contiguous prefix commits stay zero-copy).
//!
//! Optimal throughput stopping:
//! By linearity of expectation, a tree `T` rooted at node `0` emits
//! `E(T) = 1 + sum_{v != 0} P(reach v)` tokens in expectation. Adding the next best candidate `v`
//! increases expected tokens/sec `E(T) / C(|T|)` iff
//! `P(reach v) > E(T) * (C(|T|+1) - C(|T|)) / C(|T|)`.
//!
//! Target-RNG coupling (EI-D8 bit-exact):
//! When sampling with `temperature > 0`, the target's deterministic draw
//! `u_d = uniform(seed_root, next_pos + d)` is known in advance. After applying the request's
//! sampling transforms (`logit_bias`, penalties, `temperature`, `top_k`, `top_p`, `min_p`) to the
//! drafter's `k` conditional candidates, each candidate's CDF interval `[lo, hi]` is scored with a
//! boundary-pinned telescoping logistic kernel (`F(0) = 0`, `F(1) = 1`, `F(b) = sigmoid((b-u)/s)`
//! for interior `0 < b < 1`). This focuses the tree on the exact candidate `u_d` hits while
//! automatically adding sibling branches whenever `u_d` sits near an interior CDF boundary.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::lookup::LookupProposal;
use crate::select::DraftLattice;
use crate::twin::select::score;

/// Maximum branching factor expanded per tree node for greedy decoding.
const MAX_BRANCH: usize = 4;
/// Maximum branching factor expanded per tree node for sampled / lossless decoding.
const MAX_BRANCH_SAMPLED: usize = 6;
/// Maximum number of calibrated depth buckets (`0..8`).
const DEPTH_BUCKETS: usize = 8;

/// Per-stream speculative verify-width cap (`VCAP`) for `streams` concurrent active decoding slots
/// sharing a `max_decode_rows`-row batch decode budget:
/// - When `max_decode_rows <= 16` (single 16-row verify tile):
///   - `streams <= 1`: `8.min(max_decode_rows)` (`8` rows keeps solo verify in the fast `<= 8`-row
///     single-pass MoE and `n_rt = 2` attention regime without `> 8`-row 196K expert-read slowdown).
///   - `streams == 2`: `6.min(max_decode_rows / 2)` (`6` rows/slot = `12` total verify rows, bounding
///     distinct active MoE experts `D` per round).
///   - `streams >= 3`: `(max_decode_rows / streams).clamp(2, 4)` (`4` rows/slot at `3–4` streams,
///     `3` at `5`, `2` at `6–8`).
/// - When `max_decode_rows > 16` (decoupled batch decode budget, e.g. `64` rows with per-slot `<= 16`):
///   - `streams <= 1`: `8.min(max_decode_rows)` (solo stays capped at `8`).
///   - `streams >= 2`: `(max_decode_rows / streams).clamp(2, 8)` (`8` rows/slot for `2..=8` streams
///     up to `8 × 8 = 64`, scaling down smoothly to `4` at `16` streams and `2` at `32` streams).
pub fn vcap_for_streams(streams: usize, max_decode_rows: usize) -> usize {
    if streams <= 1 {
        8.min(max_decode_rows)
    } else if max_decode_rows <= 16 {
        if streams == 2 {
            6.min(max_decode_rows / 2)
        } else {
            (max_decode_rows / streams).clamp(2, 4)
        }
    } else {
        (max_decode_rows / streams).clamp(2, 8)
    }
}

/// Solo speculative verify-width cap (`VCAP`) at context depth `anchor`:
/// - Returns `16.min(max_decode_rows)` when `skip_drafter || (kv_is_q8 && anchor >= 65_536)`
///   (pure lookup chains pay 0 ms draft latency, and deep-context Q8 KV decode halves KV-read
///   bandwidth so `16` verify rows improve throughput over `8`).
/// - Otherwise returns `8.min(max_decode_rows)`.
pub fn solo_vcap_at(
    max_decode_rows: usize,
    anchor: u64,
    kv_is_q8: bool,
    skip_drafter: bool,
) -> usize {
    if skip_drafter || (kv_is_q8 && anchor >= 65_536) {
        16.min(max_decode_rows)
    } else {
        8.min(max_decode_rows)
    }
}

/// Hardware cost model (milliseconds) used for optimal throughput tree sizing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TreeCost {
    /// Fixed round latency (ms) for 1 verify row (+ draft latency when drafter ran).
    pub base_ms: f64,
    /// Marginal verify latency (ms) per additional speculative row in `2..=8`.
    pub row_slope_ms: f64,
    /// Marginal verify latency (ms) per additional speculative row in `9..=16`.
    pub row_slope_hi_ms: f64,
}

impl Default for TreeCost {
    fn default() -> Self {
        Self {
            base_ms: 20.5,
            row_slope_ms: 1.25,
            row_slope_hi_ms: 1.25,
        }
    }
}

impl TreeCost {
    /// Predicted round latency (ms) at `rows` (`>= 1`) verify rows.
    pub fn eval_ms(&self, rows: usize) -> f64 {
        if rows <= 1 {
            self.base_ms
        } else if rows <= 8 {
            self.base_ms + self.row_slope_ms * (rows - 1) as f64
        } else {
            self.base_ms + 7.0 * self.row_slope_ms + self.row_slope_hi_ms * (rows - 8) as f64
        }
    }

    /// Marginal latency (ms) of growing the tree to `next_rows` (`>= 2`) rows.
    pub fn marginal_ms(&self, next_rows: usize) -> f64 {
        if next_rows <= 8 {
            self.row_slope_ms
        } else {
            self.row_slope_hi_ms
        }
    }
}

/// Hardware draft/verify cost model that feeds [`TreeCost`].
///
/// Calibrated once at startup (`from_calibration` inside `warm_spec_pipelines`) so optimal
/// stopping adapts automatically across Apple Silicon GPU tiers (e.g. M5 Max vs M5 Pro) while
/// staying 100% deterministic across live requests (immune to runtime wall-clock jitter).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostModel {
    pub draft_ms: f64,
    pub verify_base_ms: f64,
    pub verify_slope_ms: f64,
    pub verify_slope_hi_ms: f64,
    /// Bytes per stored KV element (`4.0` for F32, `2.0` for BF16/F16, `1.125` for Q8+scales).
    pub kv_elem_bytes: f64,
    pub calibrated: bool,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            draft_ms: 3.5,
            verify_base_ms: 17.5,
            verify_slope_ms: 1.25,
            verify_slope_hi_ms: 1.25,
            kv_elem_bytes: 2.0,
            calibrated: false,
        }
    }
}

impl CostModel {
    /// Build a frozen, deterministic hardware cost model from warm startup timings (ms) at
    /// `1`, `8`, and `16` verify rows plus one `draft_lattice` pass.
    pub fn from_calibration(
        draft_ms: f64,
        verify_1_ms: f64,
        verify_8_ms: f64,
        verify_16_ms: f64,
    ) -> Self {
        let base = if verify_1_ms.is_finite() && verify_1_ms > 0.0 {
            verify_1_ms.clamp(0.02, 500.0)
        } else {
            17.5
        };
        let d_ms = if draft_ms.is_finite() && draft_ms >= 0.0 {
            draft_ms.clamp(0.01, 200.0)
        } else {
            3.5
        };
        let lo_floor = (0.015 * base).max(1e-3);
        let hi_ceil = (0.35 * base).max(10.0);
        let slope_lo = if verify_8_ms.is_finite() && verify_8_ms > 0.0 {
            ((verify_8_ms - base) / 7.0).clamp(lo_floor, hi_ceil)
        } else {
            (0.07 * base).clamp(lo_floor, hi_ceil)
        };
        let v8_eff = base + 7.0 * slope_lo;
        let slope_hi = if verify_16_ms.is_finite() && verify_16_ms > 0.0 {
            ((verify_16_ms - v8_eff) / 8.0).clamp(slope_lo * 0.75, hi_ceil)
        } else {
            slope_lo
        };
        Self {
            draft_ms: d_ms,
            verify_base_ms: base,
            verify_slope_ms: slope_lo,
            verify_slope_hi_ms: slope_hi,
            kv_elem_bytes: 2.0,
            calibrated: true,
        }
    }

    /// Set the KV store element size in bytes (`4.0` for F32, `2.0` for BF16/F16, `1.125` for Q8)
    /// so deep-context KV-read latency scales accurately with the live store dtype.
    pub fn with_kv_elem_bytes(mut self, bytes: f64) -> Self {
        if bytes.is_finite() && bytes > 0.0 {
            self.kv_elem_bytes = bytes.clamp(0.5, 8.0);
        }
        self
    }

    pub fn is_calibrated(&self) -> bool {
        self.calibrated
    }

    pub fn record_draft(&mut self, wall_ms: f64) {
        if self.calibrated {
            return;
        }
        if wall_ms.is_finite() && wall_ms >= 0.0 {
            self.draft_ms = (0.85 * self.draft_ms + 0.15 * wall_ms).clamp(0.05, 200.0);
        }
    }

    pub fn record_verify(&mut self, rows: usize, wall_ms: f64) {
        if self.calibrated || !wall_ms.is_finite() || wall_ms <= 0.0 || rows == 0 {
            return;
        }
        if rows == 1 {
            self.verify_base_ms = (0.80 * self.verify_base_ms + 0.20 * wall_ms).clamp(0.05, 500.0);
        } else if rows >= 2 {
            let lo_floor = (0.015 * self.verify_base_ms).max(1e-3);
            let hi_ceil = (0.35 * self.verify_base_ms).max(10.0);
            let obs_slope =
                ((wall_ms - self.verify_base_ms) / (rows - 1) as f64).clamp(lo_floor, hi_ceil);
            self.verify_slope_ms = 0.90 * self.verify_slope_ms + 0.10 * obs_slope;
            self.verify_slope_hi_ms = self.verify_slope_ms;
        }
    }

    /// Cost model for a round at `pos = 0` that runs DFlash2 (`include_draft = true`) or skips it.
    pub fn tree_cost(&self, include_draft: bool) -> TreeCost {
        self.tree_cost_at(include_draft, 0)
    }

    /// Cost model for a round at KV context depth `pos` tokens.
    ///
    /// Adds the deterministic per-1K-token KV-read latency scaled by [`Self::kv_elem_bytes`]
    /// (`2.0` BF16, `4.0` F32, `1.125` Q8) and derived from boot-calibrated `verify_base_ms` so it
    /// tracks Apple Silicon memory-bandwidth tiers while staying 100% deterministic. Rows `1..=8`
    /// share KV loads in a single pass; rows `9..=16` add a modest depth-proportional ALU slope.
    pub fn tree_cost_at(&self, include_draft: bool, pos: u64) -> TreeCost {
        let kv_scale = (self.kv_elem_bytes / 2.0).clamp(0.25, 4.0);
        let pos_k = pos as f64 / 1000.0;
        let kv_ms = self.verify_base_ms * (0.0055 * kv_scale) * pos_k;
        let kv_slope_hi_ms = self.verify_base_ms * 0.00010 * pos_k;
        TreeCost {
            base_ms: self.verify_base_ms + kv_ms + if include_draft { self.draft_ms } else { 0.0 },
            row_slope_ms: self.verify_slope_ms,
            row_slope_hi_ms: self.verify_slope_hi_ms + kv_slope_hi_ms,
        }
    }
}

/// Request sampling parameters handed to [`build_tree`].
#[derive(Clone, Debug)]
pub enum TreeSampling<'a> {
    Greedy,
    /// Seed-exact RNG-coupled sampled mode (`EI-D8`): scores drafter CDF intervals against the
    /// pre-known target uniform draws `uniforms`.
    Sampled {
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        repetition_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        logit_bias: &'a [(u32, f32)],
        prior: &'a [u32],
        /// Deterministic target uniform draws `uniform(seed_root, next_pos + d)` for `d = 0..`.
        uniforms: &'a [f64],
        defined_vocab: u32,
        masked_ids: &'a [u32],
    },
    /// Lossless speculative rejection sampling mode (unseeded `T > 0`): samples distinct children
    /// without replacement directly from the drafter's post-transform distribution `q_j` and stores
    /// each child's exact sparse `q_j` on [`DraftTree::proposal_q`] for exact `min(1, p/q)` +
    /// residual verification.
    Lossless {
        temperature: f32,
        top_k: u32,
        top_p: f32,
        min_p: f32,
        repetition_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        logit_bias: &'a [(u32, f32)],
        prior: &'a [u32],
        /// Domain-separated RNG seed for drafter sampling (independent of target verification RNG).
        draft_seed: u64,
        /// Starting output position `next_pos` for depth-0 children.
        pos0: u64,
        defined_vocab: u32,
        masked_ids: &'a [u32],
    },
}

/// Online per-request calibrator for greedy DFlash2 probabilities, sampled CDF hit rates,
/// lossless rejection-sampling hit rates, and prompt-lookup reliability.
#[derive(Clone, Debug)]
pub struct AcceptanceModel {
    greedy_slope: f32,
    greedy_bias: [f32; DEPTH_BUCKETS],
    cdf_sigma: f32,
    cdf_scale: [f32; DEPTH_BUCKETS],
    lossless_alpha: [f32; DEPTH_BUCKETS],
    lookup_trust: f32,
}

impl Default for AcceptanceModel {
    fn default() -> Self {
        Self {
            greedy_slope: 1.0,
            greedy_bias: [0.0; DEPTH_BUCKETS],
            cdf_sigma: 0.07,
            cdf_scale: [0.95; DEPTH_BUCKETS],
            lossless_alpha: [0.84, 0.80, 0.77, 0.74, 0.72, 0.70, 0.68, 0.66],
            lookup_trust: 0.85,
        }
    }
}

impl AcceptanceModel {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn lookup_trust(&self) -> f32 {
        self.lookup_trust
    }

    /// True when a prompt-lookup match is strong and reliable enough to skip the GPU drafter
    /// forward pass completely and verify a pure lookup chain directly.
    pub fn can_skip_drafter(&self, match_len: usize, prop_len: usize, max_depth: usize) -> bool {
        match_len >= 10 && self.lookup_trust >= 0.72 && prop_len >= max_depth.min(8)
    }

    /// Calibrated acceptance probability for greedy decoding from drafter softmax probability `q`.
    pub fn greedy_prob(&self, q: f32, depth_slot: usize) -> f32 {
        let qc = q.clamp(1e-4, 1.0 - 1e-4);
        let logit_q = (qc / (1.0 - qc)).ln();
        let b = self.greedy_bias[depth_slot.min(DEPTH_BUCKETS - 1)];
        sigmoid(self.greedy_slope * logit_q + b).clamp(0.005, 0.99)
    }

    /// Update greedy calibrator with one verified `(raw_q, depth_slot, hit)` observation.
    pub fn observe_greedy(&mut self, raw_q: f32, depth_slot: usize, hit: bool) {
        let qc = raw_q.clamp(1e-4, 1.0 - 1e-4);
        let logit_q = (qc / (1.0 - qc)).ln();
        let d = depth_slot.min(DEPTH_BUCKETS - 1);
        let pred = sigmoid(self.greedy_slope * logit_q + self.greedy_bias[d]);
        let y = if hit { 1.0 } else { 0.0 };
        let err = y - pred;
        let lr = 0.02;
        self.greedy_bias[d] = (self.greedy_bias[d] + lr * err).clamp(-0.8, 0.8);
        self.greedy_slope = (self.greedy_slope + 0.006 * err * logit_q).clamp(0.6, 1.6);
    }

    /// Raw boundary-pinned telescoping CDF hit kernel for interval `[lo, hi]` and target draw `u`.
    /// `F(0) = 0` and `F(1) = 1` exactly; interior boundaries `0 < b < 1` are smoothed with
    /// logistic scale `cdf_sigma`.
    pub fn raw_sampled_cdf_hit(&self, lo: f64, hi: f64, u: f64) -> f32 {
        let sig = self.cdf_sigma as f64;
        let f_lo = if lo <= 1e-7 {
            0.0
        } else if lo >= 1.0 - 1e-7 {
            1.0
        } else {
            sigmoid_f64((lo - u) / sig)
        };
        let f_hi = if hi <= 1e-7 {
            0.0
        } else if hi >= 1.0 - 1e-7 {
            1.0
        } else {
            sigmoid_f64((hi - u) / sig)
        };
        (f_hi - f_lo).clamp(0.0, 1.0) as f32
    }

    /// Calibrated sampled hit probability for interval `[lo, hi]` at target uniform draw `u`.
    pub fn sampled_prob(&self, lo: f64, hi: f64, u: f64, depth_slot: usize) -> (f32, f32) {
        let raw = self.raw_sampled_cdf_hit(lo, hi, u);
        let scale = self.cdf_scale[depth_slot.min(DEPTH_BUCKETS - 1)];
        let cal = (scale * raw).clamp(0.002, 0.98);
        (cal, raw)
    }

    /// Update sampled calibrator with one verified `(raw_cdf_hit, depth_slot, hit)` observation.
    pub fn observe_sampled(&mut self, raw_hit: f32, depth_slot: usize, hit: bool) {
        if raw_hit < 0.05 {
            return;
        }
        let d = depth_slot.min(DEPTH_BUCKETS - 1);
        let y = if hit { 1.0 } else { 0.0 };
        let pred = (self.cdf_scale[d] * raw_hit).clamp(0.01, 0.99);
        let err = y - pred;
        self.cdf_scale[d] = (self.cdf_scale[d] + 0.025 * err).clamp(0.55, 0.98);
    }

    /// Expected primary-child acceptance probability under lossless Block Verification / rejection
    /// sampling, depending ONLY on the drafter's pre-draw distribution concentration `top1` and
    /// `depth_slot` (never on the realized random draw `c`, preserving 100% unbiased lossless
    /// verification).
    ///
    /// Maps `top1` steeply enough that confident turns (`top1 >= 0.90`) build deep linear chains
    /// while uncertain `<think>` turns (`top1 = 0.15..0.35`) accurately discount primary reach and
    /// admit high-value depth-1/depth-2 sibling branches instead of wasting rows on dead chain tails.
    pub fn lossless_primary_prob(&self, top1: f32, depth_slot: usize) -> f32 {
        let base = self.lossless_alpha[depth_slot.min(DEPTH_BUCKETS - 1)];
        let factor = 0.42 + 0.72 * top1.clamp(0.0, 1.0);
        (base * factor).clamp(0.20, 0.97)
    }

    /// Update lossless verification calibrator with one verified primary-child `(top1, depth_slot, hit)`
    /// observation using prediction-error feedback (`y - pred`, zero double-discounting), allowing
    /// online adaptation to higher block-verified acceptance rates.
    pub fn observe_lossless(&mut self, top1: f32, depth_slot: usize, hit: bool) {
        let d = depth_slot.min(DEPTH_BUCKETS - 1);
        let pred = self.lossless_primary_prob(top1, d);
        let y = if hit { 1.0 } else { 0.0 };
        let err = y - pred;
        self.lossless_alpha[d] = (self.lossless_alpha[d] + 0.04 * err).clamp(0.25, 1.35);
    }

    /// Calibrated conditional acceptance probability for the `step_idx`-th lookup token given all
    /// prior lookup tokens matched (so the effective suffix match length is `match_len + step_idx`).
    pub fn lookup_prob(&self, match_len: usize, step_idx: usize) -> f32 {
        if match_len < 3 {
            return 0.0;
        }
        let eff_len = match_len.saturating_add(step_idx);
        let base = match eff_len {
            0..=2 => 0.0,
            3 => 0.55,
            4 => 0.72,
            5 => 0.82,
            6..=9 => 0.90,
            _ => 0.95,
        };
        let trust_scale = (self.lookup_trust / 0.85).clamp(0.15, 1.05);
        (base * trust_scale).clamp(0.05, 0.96)
    }

    /// Update lookup reliability with one verified lookup child outcome.
    pub fn observe_lookup(&mut self, hit: bool) {
        let y = if hit { 1.0 } else { 0.0 };
        self.lookup_trust = (0.88 * self.lookup_trust + 0.12 * y).clamp(0.10, 0.98);
    }
}

/// Constructed speculative verification tree (`1..=16` nodes) in topological DFS preorder.
///
/// Row `0` is always `root` (`parents[0] = u32::MAX`). Every other node has `parents[i] < i`, and
/// the highest-probability spine occupies contiguous rows `0, 1, 2, ...` so normal commits hit the
/// zero-copy prefix fast path.
#[derive(Clone, Debug)]
pub struct DraftTree {
    pub ids: Vec<u32>,
    pub parents: Vec<u32>,
    pub depth: Vec<u32>,
    pub est: Vec<f32>,
    pub children_of: Vec<Vec<usize>>,
    /// Raw single-step drafter probability (`q` for greedy, `raw_sampled_cdf_hit` for sampled,
    /// `top1` concentration for lossless primary) for online calibration; `0.0` for root/lookup.
    pub raw_prob: Vec<f32>,
    /// True if this node was proposed or confirmed by prompt lookup.
    pub from_lookup: Vec<bool>,
    /// For [`TreeSampling::Lossless`], the exact normalized proposal distribution `q_j`
    /// (`(token_id, prob)` summing to `1.0`) from which node `i` was sampled. Empty for `Greedy`,
    /// `Sampled`, and root (`i == 0`).
    pub proposal_q: Vec<Vec<(u32, f64)>>,
}

impl DraftTree {
    /// True if every node `i >= 1` has `parents[i] == i - 1` (a single linear chain).
    pub fn is_chain(&self) -> bool {
        self.parents
            .iter()
            .enumerate()
            .skip(1)
            .all(|(i, &p)| p == (i - 1) as u32)
    }
}

struct BuildNode {
    token_id: u32,
    parent: Option<usize>,
    depth: usize,
    /// Candidate index in `lattice` at `slot = depth - 1`, or `Some(0)` for root.
    cand_idx: Option<usize>,
    reach_prob: f32,
    raw_prob: f32,
    from_lookup: bool,
    on_lookup_path: bool,
    sibling_order: usize,
    proposal_q: Vec<(u32, f64)>,
}

#[derive(Clone, Debug)]
struct HeapItem {
    reach_prob: f32,
    parent: usize,
    depth: usize,
    token_id: u32,
    cand_idx: Option<usize>,
    raw_prob: f32,
    from_lookup: bool,
    on_lookup_path: bool,
    sibling_order: usize,
    proposal_q: Vec<(u32, f64)>,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.reach_prob.to_bits() == other.reach_prob.to_bits()
            && self.sibling_order == other.sibling_order
            && self.depth == other.depth
            && self.token_id == other.token_id
            && self.parent == other.parent
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.reach_prob
            .total_cmp(&other.reach_prob)
            .then_with(|| other.sibling_order.cmp(&self.sibling_order))
            .then_with(|| other.depth.cmp(&self.depth))
            .then_with(|| other.token_id.cmp(&self.token_id))
            .then_with(|| other.parent.cmp(&self.parent))
    }
}

/// Build a cost-optimal `1..=max_rows` speculative tree from an optional DFlash2 [`DraftLattice`]
/// and optional [`LookupProposal`].
#[allow(clippy::too_many_arguments)]
pub fn build_tree(
    root: u32,
    lattice: Option<&DraftLattice>,
    lookup: Option<&LookupProposal>,
    max_rows: usize,
    max_depth: usize,
    mode: &TreeSampling<'_>,
    model: &AcceptanceModel,
    cost: TreeCost,
    vocab_limit: u32,
) -> DraftTree {
    let max_rows = max_rows.clamp(1, 16);
    if max_rows == 1 || max_depth == 0 || (lattice.is_none() && lookup.is_none()) {
        return DraftTree {
            ids: vec![root],
            parents: vec![u32::MAX],
            depth: vec![0],
            est: vec![1.0],
            children_of: vec![Vec::new()],
            raw_prob: vec![0.0],
            from_lookup: vec![false],
            proposal_q: vec![Vec::new()],
        };
    }

    // Precompute prior token frequencies once if sampling penalties are active.
    let prior_counts: Option<HashMap<u32, u32>> = match mode {
        TreeSampling::Sampled {
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            prior,
            ..
        }
        | TreeSampling::Lossless {
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            prior,
            ..
        } if (*repetition_penalty != 0.0 && *repetition_penalty != 1.0)
            || *presence_penalty != 0.0
            || *frequency_penalty != 0.0 =>
        {
            let mut m = HashMap::with_capacity(prior.len().min(512));
            for &id in *prior {
                *m.entry(id).or_insert(0) += 1;
            }
            Some(m)
        }
        _ => None,
    };

    let is_lossless = matches!(mode, TreeSampling::Lossless { .. });

    let mut nodes: Vec<BuildNode> = Vec::with_capacity(max_rows);
    let mut children_raw: Vec<Vec<usize>> = Vec::with_capacity(max_rows);
    nodes.push(BuildNode {
        token_id: root,
        parent: None,
        depth: 0,
        cand_idx: Some(0),
        reach_prob: 1.0,
        raw_prob: 0.0,
        from_lookup: false,
        on_lookup_path: lookup.is_some(),
        sibling_order: 0,
        proposal_q: Vec::new(),
    });
    children_raw.push(Vec::new());

    let mut heap: BinaryHeap<HeapItem> = BinaryHeap::new();
    expand_node(
        0,
        &nodes,
        lattice,
        lookup,
        max_depth,
        mode,
        prior_counts.as_ref(),
        model,
        vocab_limit,
        &mut heap,
    );

    let mut expected_tokens: f64 = 1.0;

    while nodes.len() < max_rows {
        let Some(item) = heap.pop() else {
            break;
        };
        // Skip duplicate token under the same parent.
        if children_raw[item.parent]
            .iter()
            .any(|&c| nodes[c].token_id == item.token_id)
        {
            continue;
        }
        // Optimal throughput stopping: guarantee up to 8 rows for plausible candidates (>= 0.03) so
        // the core tree fills 1-slot and paired 8-row NAX tiles cleanly, then admit rows 9..=16
        // while marginal reach probability pays for the measured per-row verify latency slope.
        if nodes.len() >= 2 {
            let cur_ms = cost.eval_ms(nodes.len());
            let marg_ms = cost.marginal_ms(nodes.len() + 1);
            let min_reach = if nodes.len() < 8 {
                0.03
            } else if cur_ms > 0.0 {
                (0.75 * expected_tokens * (marg_ms / cur_ms)).max(0.025)
            } else {
                0.025
            };
            if (item.reach_prob as f64) < min_reach {
                break;
            }
        }

        let new_id = nodes.len();
        nodes.push(BuildNode {
            token_id: item.token_id,
            parent: Some(item.parent),
            depth: item.depth,
            cand_idx: item.cand_idx,
            reach_prob: item.reach_prob,
            raw_prob: item.raw_prob,
            from_lookup: item.from_lookup,
            on_lookup_path: item.on_lookup_path,
            sibling_order: item.sibling_order,
            proposal_q: item.proposal_q,
        });
        children_raw[item.parent].push(new_id);
        children_raw.push(Vec::new());
        expected_tokens += item.reach_prob as f64;

        if nodes.len() < max_rows {
            expand_node(
                new_id,
                &nodes,
                lattice,
                lookup,
                max_depth,
                mode,
                prior_counts.as_ref(),
                model,
                vocab_limit,
                &mut heap,
            );
        }
    }

    // Order each node's children for DFS preorder:
    // - In `Lossless` mode, preserve exact sequential without-replacement `sibling_order`
    // (`0, 1, 2, ...`, which is also strictly descending in `reach_prob` so the primary spine
    // still occupies contiguous rows `0, 1, 2, ...`).
    // - Otherwise, sort by `reach_prob` descending (tie-break `token_id` ascending).
    for ch in &mut children_raw {
        if is_lossless {
            ch.sort_by_key(|&a| nodes[a].sibling_order);
            debug_assert!(
                ch.iter()
                    .enumerate()
                    .all(|(idx, &c)| nodes[c].sibling_order == idx),
                "lossless siblings must form a contiguous prefix 0..m"
            );
        } else {
            ch.sort_by(|&a, &b| {
                nodes[b]
                    .reach_prob
                    .total_cmp(&nodes[a].reach_prob)
                    .then_with(|| nodes[a].token_id.cmp(&nodes[b].token_id))
            });
        }
    }

    let n = nodes.len();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut stack: Vec<usize> = vec![0];
    while let Some(u) = stack.pop() {
        order.push(u);
        for &c in children_raw[u].iter().rev() {
            stack.push(c);
        }
    }
    debug_assert_eq!(order.len(), n);

    let mut old_to_new = vec![0usize; n];
    for (new_i, &old_i) in order.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }

    let mut ids = Vec::with_capacity(n);
    let mut parents = Vec::with_capacity(n);
    let mut depth = Vec::with_capacity(n);
    let mut est = Vec::with_capacity(n);
    let mut children_of = vec![Vec::new(); n];
    let mut raw_prob = Vec::with_capacity(n);
    let mut from_lookup = Vec::with_capacity(n);
    let mut proposal_q = Vec::with_capacity(n);

    for (new_i, &old_i) in order.iter().enumerate() {
        let node = &mut nodes[old_i];
        ids.push(node.token_id);
        let p_new = match node.parent {
            None => u32::MAX,
            Some(po) => {
                let pn = old_to_new[po];
                debug_assert!(pn < new_i, "DFS preorder must be topological");
                children_of[pn].push(new_i);
                pn as u32
            }
        };
        parents.push(p_new);
        depth.push(node.depth as u32);
        est.push(node.reach_prob);
        raw_prob.push(node.raw_prob);
        from_lookup.push(node.from_lookup);
        proposal_q.push(std::mem::take(&mut node.proposal_q));
    }

    DraftTree {
        ids,
        parents,
        depth,
        est,
        children_of,
        raw_prob,
        from_lookup,
        proposal_q,
    }
}

/// Apply request sampling transforms (`logit_bias`, penalties, `temperature`, `top_k`, `top_p`,
/// `min_p`) to one DFlash2 lattice conditional candidate slice, returning normalized
/// `(token_id, cand_idx, prob)` sorted descending by probability.
#[allow(clippy::too_many_arguments)]
fn compute_drafter_dist(
    lat: &DraftLattice,
    slot: usize,
    pred_c: usize,
    parent_id: usize,
    nodes: &[BuildNode],
    prior_counts: Option<&HashMap<u32, u32>>,
    vocab_limit: u32,
    defined_vocab: u32,
    masked_ids: &[u32],
    logit_bias: &[(u32, f32)],
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    min_p: f32,
) -> Vec<(u32, usize, f64)> {
    let k = lat.k;
    let base_u = slot * k;
    let base_e = (slot * k + pred_c) * k;
    let vlimit = vocab_limit.min(defined_vocab);
    let rep_active = repetition_penalty != 0.0 && repetition_penalty != 1.0;
    let pres_active = presence_penalty != 0.0;
    let freq_active = frequency_penalty != 0.0;
    let pen_active = rep_active || pres_active || freq_active;

    // Only nodes with depth >= 1 are tentative additions beyond `prior` (root is already in `prior`).
    let mut path_extra: [u32; 16] = [0; 16];
    let mut path_extra_len = 0usize;
    if pen_active {
        let mut cur = parent_id;
        while let Some(p) = nodes[cur].parent {
            path_extra[path_extra_len] = nodes[cur].token_id;
            path_extra_len += 1;
            cur = p;
        }
    }

    let mut scored: Vec<(u32, usize, f64)> = Vec::with_capacity(k);
    for c in 0..k {
        let id = lat.cand[base_u + c];
        if id >= vlimit || masked_ids.contains(&id) {
            continue;
        }
        let mut z = score(lat.unary[base_u + c], lat.edges[base_e + c], lat.softcap);
        if !z.is_finite() {
            continue;
        }
        for &(bid, bias) in logit_bias {
            if bid == id {
                z += bias;
            }
        }
        if pen_active {
            let mut count = prior_counts.and_then(|m| m.get(&id).copied()).unwrap_or(0);
            for &aid in &path_extra[..path_extra_len] {
                if aid == id {
                    count += 1;
                }
            }
            if count > 0 {
                if rep_active {
                    if z > 0.0 {
                        z /= repetition_penalty;
                    } else {
                        z *= repetition_penalty;
                    }
                }
                if pres_active {
                    z -= presence_penalty;
                }
                if freq_active {
                    z -= frequency_penalty * (count as f32);
                }
            }
        }
        let val = (z as f64) / (temperature as f64);
        scored.push((id, c, val));
    }

    if scored.is_empty() {
        return Vec::new();
    }
    scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    if top_k > 0 && (top_k as usize) < scored.len() {
        scored.truncate(top_k as usize);
    }

    let max_s = scored[0].2;
    let mut sum_w = 0.0_f64;
    let mut probs: Vec<(u32, usize, f64)> = scored
        .iter()
        .map(|&(id, c, s)| {
            let w = (s - max_s).exp();
            sum_w += w;
            (id, c, w)
        })
        .collect();
    for (_, _, p) in &mut probs {
        *p /= sum_w;
    }

    if top_p < 1.0 {
        let tp = top_p as f64;
        let mut cum = 0.0_f64;
        let mut keep = 0usize;
        for (i, &(_, _, p)) in probs.iter().enumerate() {
            if i == 0 || cum < tp {
                keep = i + 1;
                cum += p;
            } else {
                break;
            }
        }
        probs.truncate(keep);
    }

    if min_p > 0.0 && !probs.is_empty() {
        let thr = (min_p as f64) * probs[0].2;
        let mut keep = 1usize;
        for (i, &(_, _, p)) in probs.iter().enumerate().skip(1) {
            if p >= thr {
                keep = i + 1;
            } else {
                break;
            }
        }
        probs.truncate(keep);
    }

    let kept_sum: f64 = probs.iter().map(|&(_, _, p)| p).sum();
    if kept_sum > 0.0 {
        for (_, _, p) in &mut probs {
            *p /= kept_sum;
        }
    }
    probs
}

#[allow(clippy::too_many_arguments)]
fn expand_node(
    parent_id: usize,
    nodes: &[BuildNode],
    lattice: Option<&DraftLattice>,
    lookup: Option<&LookupProposal>,
    max_depth: usize,
    mode: &TreeSampling<'_>,
    prior_counts: Option<&HashMap<u32, u32>>,
    model: &AcceptanceModel,
    vocab_limit: u32,
    heap: &mut BinaryHeap<HeapItem>,
) {
    let parent = &nodes[parent_id];
    let next_depth = parent.depth + 1;
    if next_depth > max_depth {
        return;
    }
    let slot = next_depth - 1;

    // Dedicated lossless path: build normalized `q_0`, compute distribution-only expected gains
    // (zero dependence on realized random draws), and sample distinct siblings without replacement.
    if let TreeSampling::Lossless {
        temperature,
        top_k,
        top_p,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
        logit_bias,
        draft_seed,
        pos0,
        defined_vocab,
        masked_ids,
        ..
    } = mode
    {
        let mut base_q: Vec<(u32, Option<usize>, f64)> = Vec::new();
        let has_lattice = if let (Some(lat), Some(pred_c)) = (lattice, parent.cand_idx)
            && slot < lat.m
        {
            let dist = compute_drafter_dist(
                lat,
                slot,
                pred_c,
                parent_id,
                nodes,
                prior_counts,
                vocab_limit,
                *defined_vocab,
                masked_ids,
                logit_bias,
                *repetition_penalty,
                *presence_penalty,
                *frequency_penalty,
                *temperature,
                *top_k,
                *top_p,
                *min_p,
            );
            base_q = dist
                .into_iter()
                .map(|(id, c, p)| (id, Some(c), p))
                .collect();
            !base_q.is_empty()
        } else {
            false
        };

        // Optional exact mixture with prompt lookup along the lookup path (`Σ q_0 == 1.0`).
        let mut lookup_info: Option<(u32, f32)> = None;
        if parent.on_lookup_path
            && let Some(lp) = lookup
            && slot < lp.tokens.len()
        {
            let ltok = lp.tokens[slot];
            let vlimit = vocab_limit.min(*defined_vocab);
            if ltok < vlimit && !masked_ids.contains(&ltok) {
                let lp_p = model.lookup_prob(lp.match_len, slot);
                if lp_p > 0.01 {
                    lookup_info = Some((ltok, lp_p));
                    if base_q.is_empty() {
                        base_q.push((ltok, None, 1.0));
                    } else {
                        let mix_w = (0.35 * lp_p as f64).clamp(0.05, 0.45);
                        for (_, _, p) in &mut base_q {
                            *p *= 1.0 - mix_w;
                        }
                        if let Some(existing) = base_q.iter_mut().find(|c| c.0 == ltok) {
                            existing.2 += mix_w;
                        } else {
                            let lat_cidx = lattice.and_then(|lat| {
                                if slot < lat.m {
                                    let row = &lat.cand[slot * lat.k..(slot + 1) * lat.k];
                                    row.iter().position(|&id| id == ltok)
                                } else {
                                    None
                                }
                            });
                            base_q.push((ltok, lat_cidx, mix_w));
                        }
                        base_q.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                    }
                }
            }
        }

        if base_q.is_empty() {
            return;
        }

        let top1 = base_q[0].2 as f32;
        let alpha_0 = if !has_lattice {
            // Pure prompt-lookup proposal `δ_{ltok}`.
            lookup_info.map_or(0.5, |(_, p)| p)
        } else {
            model.lossless_primary_prob(top1, slot)
        };
        let max_sib = if top1 < 0.45 {
            MAX_BRANCH_SAMPLED
        } else {
            MAX_BRANCH
        };
        let n_sib = base_q.len().min(max_sib);

        let mut rem_q = base_q;
        let mut rem_miss = 1.0 - alpha_0;
        let mut prev_cond_p = f32::INFINITY;

        for j in 0..n_sib {
            let rem_mass: f64 = rem_q.iter().map(|&(_, _, p)| p).sum();
            if !(rem_mass > 1e-12 && rem_mass.is_finite()) {
                break;
            }
            let q_j: Vec<(u32, f64)> = rem_q.iter().map(|&(id, _, p)| (id, p / rem_mass)).collect();

            let u = draft_uniform(
                *draft_seed,
                pos0.wrapping_add(slot as u64),
                parent_id as u64,
                j as u64,
            );
            let mut cum = 0.0_f64;
            let mut pick_idx = q_j.len() - 1;
            for (idx, &(_, p)) in q_j.iter().enumerate() {
                cum += p;
                if cum > u {
                    pick_idx = idx;
                    break;
                }
            }
            let (tok_id, cidx, _) = rem_q.remove(pick_idx);

            let raw_cond_p = if j == 0 {
                alpha_0
            } else {
                let catch_frac = if j == 1 { 0.56 } else { 0.44 };
                let gain = rem_miss * catch_frac;
                rem_miss *= 1.0 - catch_frac;
                gain
            };
            // Strictly decreasing across `j = 0, 1, 2, ...` (depends ONLY on `q_0` & `j`) so the
            // priority heap always admits a contiguous prefix `0..m` of siblings without bias.
            let cond_p = raw_cond_p.min(prev_cond_p * 0.99);
            prev_cond_p = cond_p;

            let reach_prob = parent.reach_prob * cond_p;
            if reach_prob <= 0.005 {
                break;
            }
            let is_lp = lookup_info.is_some_and(|(lt, _)| lt == tok_id);
            heap.push(HeapItem {
                reach_prob,
                parent: parent_id,
                depth: next_depth,
                token_id: tok_id,
                cand_idx: cidx,
                raw_prob: if j == 0 && has_lattice { top1 } else { 0.0 },
                from_lookup: is_lp,
                on_lookup_path: parent.on_lookup_path && is_lp,
                sibling_order: j,
                proposal_q: q_j,
            });
        }
        return;
    }

    // Candidate tuple: (token_id, cond_prob, raw_prob, cand_idx, from_lookup, on_lookup_path)
    let mut cands: Vec<(u32, f32, f32, Option<usize>, bool, bool)> =
        Vec::with_capacity(MAX_BRANCH_SAMPLED + 1);

    if let (Some(lat), Some(pred_c)) = (lattice, parent.cand_idx)
        && slot < lat.m
    {
        let k = lat.k;
        let base_u = slot * k;
        let base_e = (slot * k + pred_c) * k;

        match mode {
            TreeSampling::Greedy => {
                let mut scored: Vec<(u32, usize, f32)> = Vec::with_capacity(k);
                let mut max_z = f32::NEG_INFINITY;
                for c in 0..k {
                    let id = lat.cand[base_u + c];
                    if id >= vocab_limit {
                        continue;
                    }
                    let z = score(lat.unary[base_u + c], lat.edges[base_e + c], lat.softcap);
                    if z.is_finite() {
                        if z > max_z {
                            max_z = z;
                        }
                        scored.push((id, c, z));
                    }
                }
                if !scored.is_empty() {
                    let mut sum_w = 0.0_f64;
                    let weights: Vec<f64> = scored
                        .iter()
                        .map(|&(_, _, z)| {
                            let w = ((z - max_z) as f64).exp();
                            sum_w += w;
                            w
                        })
                        .collect();
                    let mut ranked: Vec<(u32, usize, f32, f32)> = scored
                        .iter()
                        .zip(weights)
                        .map(|(&(id, c, _), w)| {
                            let q = (w / sum_w) as f32;
                            let cp = model.greedy_prob(q, slot);
                            (id, c, cp, q)
                        })
                        .collect();
                    ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                    for &(id, c, cp, q) in ranked.iter().take(MAX_BRANCH) {
                        if cp > 0.01 {
                            cands.push((id, cp, q, Some(c), false, false));
                        }
                    }
                }
            }
            TreeSampling::Sampled {
                temperature,
                top_k,
                top_p,
                min_p,
                repetition_penalty,
                presence_penalty,
                frequency_penalty,
                logit_bias,
                uniforms,
                defined_vocab,
                masked_ids,
                ..
            } => {
                let is_greedy = *temperature == 0.0 || *top_k == 1 || *top_p == 0.0;
                if is_greedy {
                    let probs = compute_drafter_dist(
                        lat,
                        slot,
                        pred_c,
                        parent_id,
                        nodes,
                        prior_counts,
                        vocab_limit,
                        *defined_vocab,
                        masked_ids,
                        logit_bias,
                        *repetition_penalty,
                        *presence_penalty,
                        *frequency_penalty,
                        1.0,
                        0,
                        1.0,
                        0.0,
                    );
                    for &(id, c, p) in probs.iter().take(MAX_BRANCH) {
                        let q = p as f32;
                        let cp = model.greedy_prob(q, slot);
                        if cp > 0.01 {
                            cands.push((id, cp, q, Some(c), false, false));
                        }
                    }
                } else {
                    let probs = compute_drafter_dist(
                        lat,
                        slot,
                        pred_c,
                        parent_id,
                        nodes,
                        prior_counts,
                        vocab_limit,
                        *defined_vocab,
                        masked_ids,
                        logit_bias,
                        *repetition_penalty,
                        *presence_penalty,
                        *frequency_penalty,
                        *temperature,
                        *top_k,
                        *top_p,
                        *min_p,
                    );
                    let u_opt = uniforms.get(slot).copied();
                    let mut ranked: Vec<(u32, usize, f32, f32)> = Vec::with_capacity(probs.len());
                    let mut cum = 0.0_f64;
                    for &(id, c, pn) in &probs {
                        let lo = cum;
                        let hi = (cum + pn).min(1.0);
                        cum = hi;
                        let (cp, raw) = if let Some(u) = u_opt {
                            model.sampled_prob(lo, hi, u, slot)
                        } else {
                            let q = pn as f32;
                            (q.clamp(0.002, 0.98), q)
                        };
                        ranked.push((id, c, cp, raw));
                    }
                    ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                    for &(id, c, cp, raw) in ranked.iter().take(MAX_BRANCH_SAMPLED) {
                        if cp > 0.01 {
                            cands.push((id, cp, raw, Some(c), false, false));
                        }
                    }
                }
            }
            TreeSampling::Lossless { .. } => unreachable!("handled above"),
        }
    }

    // Merge prompt-lookup token along the lookup path (if valid and unmasked).
    if parent.on_lookup_path
        && let Some(lp) = lookup
        && slot < lp.tokens.len()
    {
        let ltok = lp.tokens[slot];
        let allowed = match mode {
            TreeSampling::Greedy => ltok < vocab_limit,
            TreeSampling::Sampled {
                defined_vocab,
                masked_ids,
                ..
            }
            | TreeSampling::Lossless {
                defined_vocab,
                masked_ids,
                ..
            } => ltok < vocab_limit.min(*defined_vocab) && !masked_ids.contains(&ltok),
        };
        if allowed {
            let lp_p = model.lookup_prob(lp.match_len, slot);
            if let Some(existing) = cands.iter_mut().find(|c| c.0 == ltok) {
                // Both DFlash2 and prompt-lookup agree: boost confidence and keep lattice cand_idx.
                let boosted = (1.0 - (1.0 - existing.1) * (1.0 - 0.5 * lp_p))
                    .max(lp_p)
                    .clamp(0.01, 0.98);
                existing.1 = boosted;
                existing.4 = true;
                existing.5 = true;
            } else if lp_p > 0.01 {
                // Check if `ltok` appears anywhere in the lattice slot so it can still expand DFlash2 children.
                let lat_cidx = lattice.and_then(|lat| {
                    if slot < lat.m {
                        let row = &lat.cand[slot * lat.k..(slot + 1) * lat.k];
                        row.iter().position(|&id| id == ltok)
                    } else {
                        None
                    }
                });
                cands.push((ltok, lp_p, 0.0, lat_cidx, true, true));
            }
        }
    }

    for (idx, (token_id, cond_p, raw_prob, cand_idx, from_lookup, on_lookup_path)) in
        cands.into_iter().enumerate()
    {
        let reach_prob = parent.reach_prob * cond_p;
        if reach_prob > 0.005 {
            heap.push(HeapItem {
                reach_prob,
                parent: parent_id,
                depth: next_depth,
                token_id,
                cand_idx,
                raw_prob,
                from_lookup,
                on_lookup_path,
                sibling_order: idx,
                proposal_q: Vec::new(),
            });
        }
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn draft_uniform(seed: u64, pos: u64, parent_id: u64, sib_idx: u64) -> f64 {
    let key = splitmix64(seed)
        ^ splitmix64(pos.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        ^ splitmix64(parent_id.wrapping_shl(8) | (sib_idx & 0xFF));
    let bits = splitmix64(key) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_lattice(m: usize, k: usize, cand: Vec<u32>, unary: Vec<f32>) -> DraftLattice {
        DraftLattice {
            m,
            k,
            cand,
            unary,
            edges: vec![0.0; m * k * k],
            softcap: None,
        }
    }

    #[test]
    fn greedy_confident_chain_stops_without_wasting_rows() {
        // 4 slots, k=4: candidate 0 dominates (logit 10 vs 0,0,0 -> q ≈ 0.9999).
        let mut cand = Vec::new();
        let mut unary = Vec::new();
        for s in 0..4u32 {
            cand.extend_from_slice(&[100 + s, 200 + s, 300 + s, 400 + s]);
            unary.extend_from_slice(&[10.0, 0.0, 0.0, 0.0]);
        }
        let lat = make_lattice(4, 4, cand, unary);
        let model = AcceptanceModel::default();
        let tree = build_tree(
            7,
            Some(&lat),
            None,
            16,
            7,
            &TreeSampling::Greedy,
            &model,
            TreeCost::default(),
            1000,
        );
        // Should select root + the 4 confident chain tokens and STOP (no junk branches).
        assert_eq!(tree.ids, vec![7, 100, 101, 102, 103]);
        assert!(tree.is_chain());
    }

    #[test]
    fn greedy_uncertain_split_branches_and_orders_dfs_preorder() {
        // Slot 0: 50/50 split between token 10 and token 20 (logits 5.0, 5.0, -5.0, -5.0).
        // Slot 1: confident continuation token 30 (logit 10.0) under either branch.
        let cand = vec![10, 20, 30, 40, 30, 31, 32, 33];
        let unary = vec![5.0, 5.0, -5.0, -5.0, 10.0, 0.0, 0.0, 0.0];
        let lat = make_lattice(2, 4, cand, unary);
        let model = AcceptanceModel::default();
        let tree = build_tree(
            1,
            Some(&lat),
            None,
            16,
            7,
            &TreeSampling::Greedy,
            &model,
            TreeCost::default(),
            1000,
        );
        assert!(!tree.is_chain(), "50/50 split must branch: {:?}", tree.ids);
        assert_eq!(tree.ids[0], 1);
        assert_eq!(tree.parents[0], u32::MAX);
        // Topological check: every parent < child.
        for i in 1..tree.ids.len() {
            assert!((tree.parents[i] as usize) < i);
        }
        // Both 10 and 20 must be children of root.
        let root_children_ids: Vec<u32> =
            tree.children_of[0].iter().map(|&c| tree.ids[c]).collect();
        assert!(root_children_ids.contains(&10));
        assert!(root_children_ids.contains(&20));
    }

    #[test]
    fn sampled_rng_coupling_targets_exact_cdf_hit_and_branches_near_boundary() {
        // Slot 0: 3 equal candidates with probabilities 1/3 each:
        // id=10: [0.0, 0.333], id=20: [0.333, 0.667], id=30: [0.667, 1.0].
        let lat = make_lattice(1, 3, vec![10, 20, 30], vec![4.0, 4.0, 4.0]);
        let model = AcceptanceModel::default();

        // Case A: u = 0.85 squarely inside token 30's [0.667, 1.0].
        let u_hi = [0.85];
        let mode_hi = TreeSampling::Sampled {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: &[],
            prior: &[],
            uniforms: &u_hi,
            defined_vocab: 100,
            masked_ids: &[],
        };
        let t_hi = build_tree(
            1,
            Some(&lat),
            None,
            8,
            4,
            &mode_hi,
            &model,
            TreeCost::default(),
            100,
        );
        // Primary child MUST be token 30 (index 1 in DFS preorder)!
        assert_eq!(t_hi.ids[1], 30);

        // Case B: u = 0.333 right on the boundary between token 10 and token 20!
        let u_mid = [0.333];
        let mode_mid = TreeSampling::Sampled {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: &[],
            prior: &[],
            uniforms: &u_mid,
            defined_vocab: 100,
            masked_ids: &[],
        };
        let t_mid = build_tree(
            1,
            Some(&lat),
            None,
            8,
            4,
            &mode_mid,
            &model,
            TreeCost::default(),
            100,
        );
        let rc: Vec<u32> = t_mid.children_of[0].iter().map(|&c| t_mid.ids[c]).collect();
        assert!(
            rc.contains(&10) && rc.contains(&20),
            "boundary must branch: {rc:?}"
        );
    }

    #[test]
    fn pure_lookup_chain_builds_up_to_16_rows() {
        let lp = LookupProposal {
            tokens: (100..120).collect(),
            match_len: 14,
        };
        let model = AcceptanceModel::default();
        let tree = build_tree(
            5,
            None,
            Some(&lp),
            16,
            15,
            &TreeSampling::Greedy,
            &model,
            CostModel::default().tree_cost(false),
            1000,
        );
        assert!(tree.is_chain());
        assert!(tree.ids.len() >= 10 && tree.ids.len() <= 16);
        assert_eq!(tree.ids[0], 5);
        assert_eq!(tree.ids[1], 100);
        assert!(tree.from_lookup[1]);
    }

    #[test]
    fn cost_model_from_calibration_scales_to_m5_pro_and_locks_determinism() {
        // Simulated M5 Pro profile (~0.5x M5 Max BW): 1-row verify 32.5 ms, 8-row 48.0 ms, 16-row 67.0 ms, draft 6.5 ms.
        // Without boot calibration, a frozen 17.5 ms base would mis-estimate slope as (48.0 - 17.5)/7 = 4.36 ms/row (~2x high)
        // and starve rows 6..=16.
        let mut cm = CostModel::from_calibration(6.5, 32.5, 48.0, 67.0);
        assert!(cm.is_calibrated());
        assert!((cm.verify_base_ms - 32.5).abs() < 1e-9);
        assert!((cm.verify_slope_ms - (48.0 - 32.5) / 7.0).abs() < 1e-9);
        assert!((cm.verify_slope_hi_ms - (67.0 - 48.0) / 8.0).abs() < 1e-9);

        let before = cm;
        cm.record_draft(99.0);
        cm.record_verify(8, 120.0);
        assert_eq!(
            cm, before,
            "calibrated CostModel must ignore live wall-clock jitter"
        );

        // Moderately confident 7-step chain (logit +2.0 vs -2.0 -> p ~ 0.98 per step, reach > 0.85):
        // calibrated M5 Pro cost model must admit all 8 chain rows instead of chopping at 5.
        let mut cand = Vec::new();
        let mut unary = Vec::new();
        for s in 0..7u32 {
            cand.extend_from_slice(&[100 + s, 200 + s, 300 + s, 400 + s]);
            unary.extend_from_slice(&[3.0, -3.0, -5.0, -5.0]);
        }
        let lat = make_lattice(7, 4, cand, unary);
        let acc = AcceptanceModel::default();
        let tree = build_tree(
            1,
            Some(&lat),
            None,
            16,
            7,
            &TreeSampling::Greedy,
            &acc,
            cm.tree_cost(true),
            1000,
        );
        assert_eq!(
            tree.ids.len(),
            8,
            "calibrated M5 Pro tree must not starve rows 6..=8"
        );
    }

    #[test]
    fn depth_aware_cost_model_admits_wider_trees_at_deep_context() {
        let cm = CostModel::from_calibration(3.5, 18.0, 26.0, 35.0);
        assert_eq!(cm.tree_cost(true), cm.tree_cost_at(true, 0));
        assert!(
            cm.tree_cost_at(true, 150_000).base_ms > cm.tree_cost_at(true, 0).base_ms + 10.0,
            "150K KV depth must materially increase fixed base_ms"
        );
        assert_eq!(
            cm.tree_cost_at(true, 150_000).row_slope_ms,
            cm.tree_cost_at(true, 0).row_slope_ms,
            "NAX per-row slope must stay unchanged across KV depth"
        );

        // High-entropy uncertain lattice (4 competitive options per step).
        let mut cand = Vec::new();
        let mut unary = Vec::new();
        for s in 0..4u32 {
            cand.extend_from_slice(&[100 + s * 10, 101 + s * 10, 102 + s * 10, 103 + s * 10]);
            unary.extend_from_slice(&[1.4, 1.1, 0.8, 0.5]);
        }
        let lat = make_lattice(4, 4, cand, unary);
        let acc = AcceptanceModel::default();
        let tree_short = build_tree(
            1,
            Some(&lat),
            None,
            16,
            4,
            &TreeSampling::Greedy,
            &acc,
            cm.tree_cost_at(true, 0),
            1000,
        );
        let tree_deep = build_tree(
            1,
            Some(&lat),
            None,
            16,
            4,
            &TreeSampling::Greedy,
            &acc,
            cm.tree_cost_at(true, 150_000),
            1000,
        );
        assert!(
            tree_deep.ids.len() > tree_short.ids.len(),
            "150K context must admit more speculative rows than pos=0: deep={} short={}",
            tree_deep.ids.len(),
            tree_short.ids.len()
        );
        assert!(tree_deep.ids.len() <= 16);
    }

    #[test]
    fn lossless_tree_proposals_are_distinct_normalized_and_without_replacement() {
        let mut cand = Vec::new();
        let mut unary = Vec::new();
        for s in 0..4u32 {
            cand.extend_from_slice(&[
                10 + s * 10,
                11 + s * 10,
                12 + s * 10,
                13 + s * 10,
                14 + s * 10,
                15 + s * 10,
            ]);
            unary.extend_from_slice(&[2.0, 1.8, 1.5, 1.2, 0.9, 0.6]);
        }
        let lat = make_lattice(4, 6, cand, unary);
        let lp = LookupProposal {
            tokens: vec![99, 100, 101, 102],
            match_len: 6,
        };
        let acc = AcceptanceModel::default();
        let mode = TreeSampling::Lossless {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: &[],
            prior: &[],
            draft_seed: 0xCAFE_BABE_1234,
            pos0: 42,
            defined_vocab: 1000,
            masked_ids: &[],
        };
        let cm = CostModel::from_calibration(3.5, 18.0, 26.0, 35.0);
        let tree = build_tree(
            7,
            Some(&lat),
            Some(&lp),
            16,
            4,
            &mode,
            &acc,
            cm.tree_cost_at(true, 100_000),
            1000,
        );
        assert!(tree.ids.len() > 4, "tree should expand: {}", tree.ids.len());
        assert!(tree.proposal_q[0].is_empty(), "root has no proposal_q");

        for parent in 0..tree.ids.len() {
            let ch = &tree.children_of[parent];
            let mut seen = Vec::new();
            for &c in ch {
                let cid = tree.ids[c];
                assert!(!seen.contains(&cid), "duplicate sibling {cid}");
                let q = &tree.proposal_q[c];
                assert!(
                    !q.is_empty(),
                    "non-root lossless node must carry proposal_q"
                );
                let sum: f64 = q.iter().map(|&(_, p)| p).sum();
                assert!((sum - 1.0).abs() < 1e-12, "proposal_q sum={sum}");
                let qc = q
                    .iter()
                    .find(|&&(id, _)| id == cid)
                    .map_or(0.0, |&(_, p)| p);
                assert!(
                    qc > 0.0,
                    "sampled child {cid} must have positive mass in q_j"
                );
                // Without-replacement check: no prior sibling appears in subsequent `q_j`.
                for &prev in &seen {
                    assert!(
                        q.iter().all(|&(id, _)| id != prev),
                        "without-replacement violated: prior sibling {prev} still in q_j"
                    );
                }
                seen.push(cid);
            }
        }

        // Pure prompt-lookup lossless fallback (`lattice = None`) emits delta proposal `[(ltok, 1.0)]`.
        let pure_lp = build_tree(
            7,
            None,
            Some(&lp),
            16,
            4,
            &mode,
            &acc,
            cm.tree_cost_at(false, 100_000),
            1000,
        );
        assert!(pure_lp.is_chain());
        assert_eq!(pure_lp.ids[1], 99);
        assert_eq!(pure_lp.proposal_q[1], vec![(99, 1.0)]);

        // Verify `observe_lossless` prediction-error calibration never double-discounts high-entropy
        // `top1 = 0.25` turns and solo 16-row tile fills >= 10 rows at 50K context.
        let mut cal_acc = AcceptanceModel::default();
        for i in 0..200 {
            let hit = (i % 10) < 6; // 60% observed primary hit rate
            cal_acc.observe_lossless(0.25, 0, hit);
            cal_acc.observe_lossless(0.25, 1, hit);
        }
        let pred0 = cal_acc.lossless_primary_prob(0.25, 0);
        assert!(
            (pred0 - 0.60).abs() < 0.08,
            "calibrated primary prob must converge near true 0.60 without double-discounting: {pred0:.3}"
        );
        let solo_deep = build_tree(
            7,
            Some(&lat),
            None,
            16,
            7,
            &mode,
            &cal_acc,
            cm.tree_cost_at(true, 50_000),
            1000,
        );
        assert!(
            solo_deep.ids.len() >= 10 && solo_deep.ids.len() <= 16,
            "calibrated lossless solo tree at 50K must fill >= 10 rows: got {}",
            solo_deep.ids.len()
        );
    }

    #[test]
    fn lossless_uncertain_branches_within_eight_rows_and_grows_beyond_eight_solo() {
        // Uncertain `<think>` lattice: 6 nearly flat candidates (`top1 ≈ 0.22`) across 7 slots.
        let mut cand = Vec::new();
        let mut unary = Vec::new();
        for s in 0..7u32 {
            cand.extend_from_slice(&[
                10 + s * 10,
                11 + s * 10,
                12 + s * 10,
                13 + s * 10,
                14 + s * 10,
                15 + s * 10,
            ]);
            unary.extend_from_slice(&[1.2, 1.05, 0.95, 0.85, 0.75, 0.65]);
        }
        let lat_unc = make_lattice(7, 6, cand, unary);
        let acc = AcceptanceModel::default();
        let mode = TreeSampling::Lossless {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: &[],
            prior: &[],
            draft_seed: 0xDEAD_BEEF_1234,
            pos0: 100,
            defined_vocab: 1000,
            masked_ids: &[],
        };
        let cm_f32 = CostModel::from_calibration(3.5, 18.0, 23.0, 30.0).with_kv_elem_bytes(4.0);
        let cm_bf16 = CostModel::from_calibration(3.5, 18.0, 23.0, 30.0).with_kv_elem_bytes(2.0);
        assert!(
            cm_f32.tree_cost_at(true, 196_000).base_ms
                > cm_bf16.tree_cost_at(true, 196_000).base_ms + 15.0,
            "F32 KV cost model must double depth KV base latency over BF16"
        );

        // Even capped at 8 rows (paired 2-slot mode), uncertain `<think>` MUST branch at depth 1!
        let tree_8 = build_tree(
            7,
            Some(&lat_unc),
            None,
            8,
            7,
            &mode,
            &acc,
            cm_f32.tree_cost_at(true, 196_000),
            1000,
        );
        assert_eq!(tree_8.ids.len(), 8);
        assert!(
            !tree_8.is_chain() && tree_8.children_of[0].len() >= 2,
            "uncertain 8-row lossless tree must branch at depth 1: children_of[0]={:?}",
            tree_8.children_of[0]
        );

        // Solo (max_rows = 16) at both short and 196K F32 depth MUST admit > 8 branching nodes!
        for pos in [0u64, 196_000] {
            let tree_16 = build_tree(
                7,
                Some(&lat_unc),
                None,
                16,
                7,
                &mode,
                &acc,
                cm_f32.tree_cost_at(true, pos),
                1000,
            );
            assert!(
                tree_16.ids.len() > 8 && !tree_16.is_chain(),
                "solo uncertain lossless tree at pos={pos} must grow > 8 nodes: len={}",
                tree_16.ids.len()
            );
        }

        // Confident code lattice (`top1 > 0.99`): MUST stay a clean linear chain!
        let mut c_conf = Vec::new();
        let mut u_conf = Vec::new();
        for s in 0..7u32 {
            c_conf.extend_from_slice(&[100 + s, 200 + s, 300 + s, 400 + s]);
            u_conf.extend_from_slice(&[10.0, 0.0, 0.0, 0.0]);
        }
        let lat_conf = make_lattice(7, 4, c_conf, u_conf);
        let tree_conf = build_tree(
            7,
            Some(&lat_conf),
            None,
            16,
            7,
            &mode,
            &acc,
            cm_f32.tree_cost_at(true, 196_000),
            1000,
        );
        assert!(
            tree_conf.is_chain() && tree_conf.ids.len() == 8,
            "confident lossless code lattice must stay a clean 8-row chain: len={} chain={}",
            tree_conf.ids.len(),
            tree_conf.is_chain()
        );
    }

    #[test]
    fn vcap_for_streams_bounds_concurrent_verify_rows() {
        assert_eq!(vcap_for_streams(0, 16), 8);
        assert_eq!(vcap_for_streams(1, 16), 8);
        assert_eq!(vcap_for_streams(1, 6), 6);
        assert_eq!(vcap_for_streams(2, 16), 6);
        assert_eq!(vcap_for_streams(3, 16), 4);
        assert_eq!(vcap_for_streams(4, 16), 4);
        assert_eq!(vcap_for_streams(5, 16), 3);
        assert_eq!(vcap_for_streams(6, 16), 2);
        assert_eq!(vcap_for_streams(7, 16), 2);
        assert_eq!(vcap_for_streams(8, 16), 2);
        for s in 1..=8 {
            assert!(
                s * vcap_for_streams(s, 16) <= 16,
                "streams={s} exceeds 16-row tile"
            );
        }
        assert_eq!(vcap_for_streams(2, 8), 4);

        // Decoupled 64-row batch budget: solo stays capped at 8, C=2..=8 get 8 rows/slot,
        // scaling down smoothly up to C=32.
        assert_eq!(vcap_for_streams(0, 64), 8);
        assert_eq!(vcap_for_streams(1, 64), 8);
        for s in 2..=8 {
            assert_eq!(vcap_for_streams(s, 64), 8);
        }
        assert_eq!(vcap_for_streams(9, 64), 7);
        assert_eq!(vcap_for_streams(12, 64), 5);
        assert_eq!(vcap_for_streams(16, 64), 4);
        assert_eq!(vcap_for_streams(32, 64), 2);
        for s in 1..=32 {
            assert!(
                s * vcap_for_streams(s, 64) <= 64,
                "streams={s} exceeds 64-row batch budget"
            );
        }
    }

    #[test]
    fn solo_vcap_at_expands_to_16_on_skip_drafter_and_deep_q8() {
        // Default solo (BF16/F16, no drafter skip): capped at 8 across all depths.
        assert_eq!(solo_vcap_at(16, 0, false, false), 8);
        assert_eq!(solo_vcap_at(16, 65_536, false, false), 8);
        assert_eq!(solo_vcap_at(16, 200_000, false, false), 8);

        // Q8 KV cache stays at 8 below 65,536 and opens to 16 at >= 65,536.
        assert_eq!(solo_vcap_at(16, 0, true, false), 8);
        assert_eq!(solo_vcap_at(16, 65_535, true, false), 8);
        assert_eq!(solo_vcap_at(16, 65_536, true, false), 16);
        assert_eq!(solo_vcap_at(16, 150_000, true, false), 16);

        // Prompt-lookup drafter skip opens to 16 at any depth and any KV dtype.
        assert_eq!(solo_vcap_at(16, 0, false, true), 16);
        assert_eq!(solo_vcap_at(16, 1024, true, true), 16);

        // Respects smaller max_decode_rows cap.
        assert_eq!(solo_vcap_at(6, 100_000, true, true), 6);
        assert_eq!(solo_vcap_at(12, 100_000, true, false), 12);
        assert_eq!(solo_vcap_at(12, 0, false, false), 8);
    }
}
