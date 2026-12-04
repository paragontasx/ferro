//! Clean-room PLE hashed n-gram ID generator (SplitMix64, deterministic Miller-Rabin primes,
//! EOS-aware `_shift_right_ignore_eos`, and streaming incremental decode state).
//!
//! Matches `PLAN-qwen4-35b-a3b.md §3.5`:
//! - Maintains a rolling `(ngram_size - 1)`-token history initialized to `eos_token_id`.
//! - Any observed EOS token resets the rolling history to `eos_token_id` so subsequent
//!   n-grams never cross a document/turn boundary.
//! - Computes `mixed_2 = (t_0 * m_0) ^ (t_1 * m_1)` for bigram heads and
//!   `mixed_3 = mixed_2 ^ (t_2 * m_2)` for trigram heads (generalized to any `ngram_size >= 2`).
//! - Maps each head `h` via `mixed.rem_euclid(vocab_size[h]) + offset[h]`.

use crate::error::{Qwen4Error, Result};

/// SplitMix64 mixing constants matching Qwen4's deterministic n-gram multiplier derivation.
pub const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
pub const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
pub const PLE_SEED_PRIME: u64 = 10_007;

/// Single-step SplitMix64 finalizer (matches Qwen4's `_splitmix64`).
pub const fn splitmix64_mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(SPLITMIX_GAMMA);
    z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_M1);
    z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_M2);
    z ^ (z >> 31)
}

/// SplitMix64 PRNG for deterministic multiplier generation.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SPLITMIX_GAMMA);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(SPLITMIX_M1);
        z = (z ^ (z >> 27)).wrapping_mul(SPLITMIX_M2);
        z ^ (z >> 31)
    }
}

/// Exact deterministic 64-bit Miller-Rabin primality test (valid for all `u64`).
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL_PRIMES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }

    let d_tz = (n - 1).trailing_zeros();
    let d = (n - 1) >> d_tz;

    // Deterministic witness bases sufficient for all u64 < 2^64.
    const WITNESSES: [u64; 7] = [2, 325, 9375, 28178, 450_775, 9_780_504, 1_795_265_022];
    for &a in &WITNESSES {
        let a_mod = a % n;
        if a_mod == 0 {
            continue;
        }
        let mut x = mod_pow_u64(a_mod, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..d_tz {
            x = mod_mul_u64(x, x, n);
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn mod_mul_u64(a: u64, b: u64, m: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(m)) as u64
}

fn mod_pow_u64(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = mod_mul_u64(acc, base, modulus);
        }
        base = mod_mul_u64(base, base, modulus);
        exp >>= 1;
    }
    acc
}

/// Returns the first `count` distinct prime numbers `>= base`.
pub fn next_primes(base: u64, count: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(count);
    let mut cand = base.max(2);
    if cand == 2 && count > 0 {
        out.push(2);
        cand = 3;
    } else if cand.is_multiple_of(2) {
        cand += 1;
    }
    while out.len() < count {
        if is_prime_u64(cand) {
            out.push(cand);
        }
        cand += 2;
    }
    out
}

/// Parameters for one PLE n-gram hashing layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleHashParams {
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<i64>,
    pub ngram_heads_vocab_sizes: Vec<i64>,
    pub ngram_heads_offsets: Vec<i64>,
}

/// Rolling token history for streaming PLE n-gram hashing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleHashState {
    /// Rolling previous tokens `[t_{i-1}, t_{i-2}, ..., t_{i-(ngram_size-1)}]`.
    /// Entries beyond sequence start or an EOS boundary hold `eos_token_id as i64`.
    pub prev: Vec<i64>,
    pub eos_token_id: i64,
}

impl PleHashState {
    /// Creates a fresh history state filled with `eos_token_id`.
    pub fn new(ngram_size: u32, eos_token_id: u32) -> Self {
        let hist_len = ngram_size.saturating_sub(1) as usize;
        Self {
            prev: vec![i64::from(eos_token_id); hist_len],
            eos_token_id: i64::from(eos_token_id),
        }
    }

    /// Resets the rolling history to `eos_token_id`.
    pub fn reset(&mut self) {
        self.prev.fill(self.eos_token_id);
    }
}

impl PleHashParams {
    /// Builds `PleHashParams` from stored `I64` buffers loaded out of safetensors.
    pub fn from_buffers(
        ngram_size: u32,
        heads_per_ngram: u32,
        eos_token_id: u32,
        layer_multipliers: Vec<i64>,
        ngram_heads_vocab_sizes: Vec<i64>,
        ngram_heads_offsets: Vec<i64>,
    ) -> Result<Self> {
        if ngram_size < 2 || heads_per_ngram == 0 {
            return Err(Qwen4Error::Config(format!(
                "invalid PLE hash dims: ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}"
            )));
        }
        let total_heads = ((ngram_size - 1) * heads_per_ngram) as usize;
        if layer_multipliers.len() != ngram_size as usize {
            return Err(Qwen4Error::Admit(format!(
                "layer_multipliers len {} != ngram_size {ngram_size}",
                layer_multipliers.len()
            )));
        }
        if ngram_heads_vocab_sizes.len() != total_heads {
            return Err(Qwen4Error::Admit(format!(
                "ngram_heads_vocab_sizes len {} != total_heads {total_heads}",
                ngram_heads_vocab_sizes.len()
            )));
        }
        if ngram_heads_offsets.len() != total_heads {
            return Err(Qwen4Error::Admit(format!(
                "ngram_heads_offsets len {} != total_heads {total_heads}",
                ngram_heads_offsets.len()
            )));
        }
        for (h, (&vs, &off)) in ngram_heads_vocab_sizes
            .iter()
            .zip(&ngram_heads_offsets)
            .enumerate()
        {
            if vs <= 0 || off < 0 {
                return Err(Qwen4Error::Admit(format!(
                    "PLE head {h} has invalid vocab_size={vs} or offset={off}"
                )));
            }
        }
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            layer_multipliers,
            ngram_heads_vocab_sizes,
            ngram_heads_offsets,
        })
    }

    /// Deterministically computes `layer_multipliers`, prime `ngram_heads_vocab_sizes`, and
    /// cumulative `ngram_heads_offsets` matching Qwen4's SplitMix64 + consecutive-prime formula.
    pub fn compute(
        vocab_size: u32,
        ngram_size: u32,
        heads_per_ngram: u32,
        ngram_vocab_size_base: u64,
        ple_layer_index: usize,
        seed: u64,
        eos_token_id: u32,
    ) -> Result<Self> {
        if ngram_size < 2 || heads_per_ngram == 0 || vocab_size == 0 {
            return Err(Qwen4Error::Config(format!(
                "invalid PLE hash params: vocab={vocab_size}, ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}"
            )));
        }
        let total_heads = ((ngram_size - 1) * heads_per_ngram) as usize;
        let skip = ple_layer_index
            .checked_mul(total_heads)
            .ok_or_else(|| Qwen4Error::Config("PLE head offset overflow".into()))?;
        let need = skip
            .checked_add(total_heads)
            .ok_or_else(|| Qwen4Error::Config("PLE prime count overflow".into()))?;
        let all_primes = next_primes(ngram_vocab_size_base, need);
        let primes = &all_primes[skip..need];

        let mut vocab_sizes = Vec::with_capacity(total_heads);
        let mut offsets = Vec::with_capacity(total_heads);
        let mut acc = 0i64;
        for &p in primes {
            let p_i64 = i64::try_from(p)
                .map_err(|_| Qwen4Error::Config(format!("PLE prime {p} overflows i64")))?;
            offsets.push(acc);
            vocab_sizes.push(p_i64);
            acc = acc
                .checked_add(p_i64)
                .ok_or_else(|| Qwen4Error::Config("PLE offset sum overflow".into()))?;
        }

        // Exact Qwen4 multiplier derivation:
        // half_bound = max(1, ((2^63 - 1) // vocab_size) // 2)
        // base_seed  = seed + 10007 * ple_layer_index
        // mult[i]    = 2 * (splitmix64((base_seed + GAMMA * (i + 1)) & MASK64) % half_bound) + 1
        let max_long = i64::MAX as u64;
        let multiplier_max = max_long / u64::from(vocab_size.max(1));
        let half_bound = (multiplier_max / 2).max(1);
        let base_seed = seed.wrapping_add(PLE_SEED_PRIME.wrapping_mul(ple_layer_index as u64));
        let mut multipliers = Vec::with_capacity(ngram_size as usize);
        for index in 0..u64::from(ngram_size) {
            let val = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index + 1));
            let mult = 2u64
                .wrapping_mul(splitmix64_mix(val) % half_bound)
                .wrapping_add(1);
            multipliers.push(mult as i64);
        }

        Self::from_buffers(
            ngram_size,
            heads_per_ngram,
            eos_token_id,
            multipliers,
            vocab_sizes,
            offsets,
        )
    }

    /// Total number of lookup heads (`(ngram_size - 1) * heads_per_ngram`).
    pub fn total_heads(&self) -> usize {
        self.ngram_heads_vocab_sizes.len()
    }

    /// Total logical rows covered by `[offset[h] .. offset[h] + vocab_size[h])`.
    pub fn total_rows(&self) -> u64 {
        self.ngram_heads_offsets
            .iter()
            .zip(&self.ngram_heads_vocab_sizes)
            .map(|(&o, &v)| (o + v) as u64)
            .max()
            .unwrap_or(0)
    }

    /// Total padded rows when split evenly across `split_parts` shards.
    pub fn padded_rows(&self, split_parts: u32) -> u64 {
        let total = self.total_rows();
        let parts = u64::from(split_parts.max(1));
        total.div_ceil(parts) * parts
    }

    /// Creates an initial rolling state for this layer.
    pub fn init_state(&self) -> PleHashState {
        PleHashState::new(self.ngram_size, self.eos_token_id)
    }

    /// Hashes one token incrementally, updating `state` in place and returning `[total_heads]` row IDs.
    pub fn hash_step(&self, state: &mut PleHashState, token_id: u32) -> Vec<u64> {
        let t0 = i64::from(token_id);
        let hpn = self.heads_per_ngram as usize;
        let mut out = Vec::with_capacity(self.total_heads());

        let mut mixed = t0.wrapping_mul(self.layer_multipliers[0]);
        for order in 2..=(self.ngram_size as usize) {
            let t_lag = state.prev[order - 2];
            mixed ^= t_lag.wrapping_mul(self.layer_multipliers[order - 1]);
            let base_h = (order - 2) * hpn;
            for j in 0..hpn {
                let h = base_h + j;
                let id =
                    mixed.rem_euclid(self.ngram_heads_vocab_sizes[h]) + self.ngram_heads_offsets[h];
                out.push(id as u64);
            }
        }

        // Advance rolling history: an EOS token resets all future context to EOS.
        if t0 == state.eos_token_id {
            state.reset();
        } else if !state.prev.is_empty() {
            state.prev.rotate_right(1);
            state.prev[0] = t0;
        }

        out
    }

    /// Hashes a batch of tokens sequentially using `state`, returning `[T][total_heads]` row IDs.
    pub fn hash_batch(&self, state: &mut PleHashState, token_ids: &[u32]) -> Vec<Vec<u64>> {
        token_ids
            .iter()
            .map(|&tok| self.hash_step(state, tok))
            .collect()
    }

    /// Vectorized prefill hashing from a fresh EOS-padded sequence start via
    /// [`shift_right_ignore_eos`].
    pub fn hash_prefill_vectorized(&self, token_ids: &[u32]) -> Vec<Vec<u64>> {
        let shifted =
            shift_right_ignore_eos(token_ids, self.ngram_size as usize, self.eos_token_id);
        let hpn = self.heads_per_ngram as usize;
        let mut out = Vec::with_capacity(token_ids.len());
        for (i, &tok0) in shifted[0].iter().enumerate() {
            let mut row = Vec::with_capacity(self.total_heads());
            let mut mixed = tok0.wrapping_mul(self.layer_multipliers[0]);
            for order in 2..=(self.ngram_size as usize) {
                mixed ^= shifted[order - 1][i].wrapping_mul(self.layer_multipliers[order - 1]);
                let base_h = (order - 2) * hpn;
                for j in 0..hpn {
                    let h = base_h + j;
                    let id = mixed.rem_euclid(self.ngram_heads_vocab_sizes[h])
                        + self.ngram_heads_offsets[h];
                    row.push(id as u64);
                }
            }
            out.push(row);
        }
        out
    }
}

/// EOS-aware right shift (`_shift_right_ignore_eos`) returning `ngram_size` lag vectors:
/// `result[0][i] = tokens[i]`, and for `lag >= 1`, `result[lag][i]` equals `tokens[i - lag]`
/// unless `i < lag` or any token in `tokens[i - lag .. i]` equals `eos_token_id`, in which
/// case it is replaced with `eos_token_id`.
pub fn shift_right_ignore_eos(
    tokens: &[u32],
    ngram_size: usize,
    eos_token_id: u32,
) -> Vec<Vec<i64>> {
    let n = tokens.len();
    let eos = i64::from(eos_token_id);
    let mut shifts = Vec::with_capacity(ngram_size);
    if ngram_size == 0 {
        return shifts;
    }
    let s0: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    shifts.push(s0);

    for lag in 1..ngram_size {
        let prev = &shifts[lag - 1];
        let mut cur = vec![eos; n];
        for i in 1..n {
            // If the immediately preceding position in the previous lag was EOS (either because
            // tokens[i - 1] == EOS or because an earlier EOS already masked prev[i - 1]),
            // keep cur[i] = EOS so n-grams never cross an EOS boundary.
            if tokens[i - 1] != eos_token_id && prev[i - 1] != eos {
                cur[i] = prev[i - 1];
            }
        }
        shifts.push(cur);
    }
    shifts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_generator_and_multipliers_are_valid() {
        let p = PleHashParams::compute(248_320, 3, 8, 10_000_000, 0, 1234, 248_044).unwrap();
        assert_eq!(p.total_heads(), 16);
        assert_eq!(
            p.layer_multipliers,
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            "must match Qwen4-35B-A3B exact SplitMix64 multipliers"
        );
        let p1 = PleHashParams::compute(248_320, 3, 8, 10_000_000, 1, 1234, 248_044).unwrap();
        assert_eq!(
            p1.layer_multipliers,
            vec![3_352_040_966_061, 19_752_442_147_475, 10_742_103_100_073]
        );
        assert!(p1.ngram_heads_vocab_sizes[0] > p.ngram_heads_vocab_sizes[15]);
        for &m in &p.layer_multipliers {
            assert!(m > 0 && m % 2 == 1, "multiplier {m} must be positive odd");
        }
        for &vs in &p.ngram_heads_vocab_sizes {
            assert!(vs >= 10_000_000);
            assert!(is_prime_u64(vs as u64), "{vs} must be prime");
        }
        // First prime >= 10_000_000 is 10_000_019.
        assert_eq!(p.ngram_heads_vocab_sizes[0], 10_000_019);
        assert_eq!(p.ngram_heads_offsets[0], 0);
        assert_eq!(p.ngram_heads_offsets[1], 10_000_019);
        // Check strictly increasing offsets and exact total rows.
        for h in 1..16 {
            assert_eq!(
                p.ngram_heads_offsets[h],
                p.ngram_heads_offsets[h - 1] + p.ngram_heads_vocab_sizes[h - 1]
            );
        }
        let padded = p.padded_rows(128);
        assert_eq!(padded % 128, 0);
        assert!(padded >= p.total_rows());
    }

    #[test]
    fn prefill_and_streaming_match_across_embedded_eos() {
        let eos = 2u32;
        let params = PleHashParams::compute(64, 3, 2, 64, 0, 1234, eos).unwrap();
        let seq = [10, 20, 30, eos, 40, 50, eos, eos, 11, 12, 13];

        // Vectorized prefill
        let vec_ids = params.hash_prefill_vectorized(&seq);

        // Step-by-step streaming decode
        let mut st = params.init_state();
        let mut step_ids = Vec::with_capacity(seq.len());
        for &tok in &seq {
            step_ids.push(params.hash_step(&mut st, tok));
        }
        assert_eq!(vec_ids, step_ids);

        // Split prefill (first 5) + decode (rest)
        let mut split_st = params.init_state();
        let mut split_ids = params.hash_batch(&mut split_st, &seq[..5]);
        for &tok in &seq[5..] {
            split_ids.push(params.hash_step(&mut split_st, tok));
        }
        assert_eq!(vec_ids, split_ids);

        // Verify post-EOS restart produces identical hashes to a fresh sequence `[40, 50]`.
        let fresh = params.hash_prefill_vectorized(&[40, 50]);
        assert_eq!(vec_ids[4], fresh[0]);
        assert_eq!(vec_ids[5], fresh[1]);
    }
}
