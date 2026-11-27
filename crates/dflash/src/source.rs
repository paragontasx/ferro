//! Host-side draft chain sources for exactness testing.
//!
//! Three GPU-free sources that need no drafter weights:
//! - [`ScriptedSource`]: proposes fixed hand-built chains per round.
//! - [`OracleSource`]: proposes a reference continuation with configurable corruption probability
//!   `wrong` (0.0 = full acceptance, 0.2/0.5 = partial, 1.0 = zero acceptance).
//! - [`RandomSource`]: proposes deterministic pseudo-random token ids in `0..valid_vocab`.

use std::collections::VecDeque;

use crate::testkit::Rng;

/// A source of draft chains `[d_1..=d_m]` for a single decode round.
pub trait ChainSource {
    /// Maximum draft tokens this source proposes in one round (typically 7).
    fn max_draft(&self) -> usize;

    /// Propose up to `m` draft tokens following `root`, where `root` sits at context position `anchor`.
    fn propose(&mut self, root: u32, anchor: u64, m: usize) -> Vec<u32>;

    /// Reset per-request state when a new request begins on a slot.
    fn on_begin(&mut self, _prompt_len: usize) {}
}

/// Proposes fixed chains round by round, recording every `(root, anchor, m)` call.
#[derive(Clone, Debug)]
pub struct ScriptedSource {
    max_draft: usize,
    rounds: VecDeque<Vec<u32>>,
    repeat_last: bool,
    pub calls: Vec<(u32, u64, usize)>,
}

impl ScriptedSource {
    pub fn new(rounds: Vec<Vec<u32>>) -> Self {
        let max_draft = rounds.iter().map(Vec::len).max().unwrap_or(7).clamp(1, 7);
        Self {
            max_draft,
            rounds: rounds.into(),
            repeat_last: false,
            calls: Vec::new(),
        }
    }

    pub fn with_max_draft(mut self, max_draft: usize) -> Self {
        self.max_draft = max_draft.max(1);
        self
    }

    pub fn repeat_last(mut self) -> Self {
        self.repeat_last = true;
        self
    }

    pub fn remaining(&self) -> usize {
        self.rounds.len()
    }
}

impl ChainSource for ScriptedSource {
    fn max_draft(&self) -> usize {
        self.max_draft
    }

    fn propose(&mut self, root: u32, anchor: u64, m: usize) -> Vec<u32> {
        self.calls.push((root, anchor, m));
        let mut chain = if self.repeat_last && self.rounds.len() == 1 {
            self.rounds.front().cloned().unwrap_or_default()
        } else {
            self.rounds.pop_front().unwrap_or_default()
        };
        chain.truncate(m.min(self.max_draft));
        chain
    }
}

/// Proposes deterministic pseudo-random token ids in `0..valid_vocab`.
#[derive(Clone, Debug)]
pub struct RandomSource {
    rng: Rng,
    valid_vocab: u32,
    max_draft: usize,
}

impl RandomSource {
    pub fn new(seed: u64, valid_vocab: u32, max_draft: usize) -> Self {
        assert!(valid_vocab > 0, "valid_vocab must be non-zero");
        Self {
            rng: Rng::new(seed),
            valid_vocab,
            max_draft: max_draft.max(1),
        }
    }
}

impl ChainSource for RandomSource {
    fn max_draft(&self) -> usize {
        self.max_draft
    }

    fn propose(&mut self, _root: u32, _anchor: u64, m: usize) -> Vec<u32> {
        let n = m.min(self.max_draft);
        (0..n)
            .map(|_| (self.rng.next_u64() % u64::from(self.valid_vocab)) as u32)
            .collect()
    }
}

/// Proposes tokens from a known reference continuation, corrupting each position independently with
/// probability `wrong` (0.0 = exact oracle, 1.0 = always wrong).
#[derive(Clone, Debug)]
pub struct OracleSource {
    truth: Vec<u32>,
    prompt_len: usize,
    wrong: f32,
    valid_vocab: u32,
    max_draft: usize,
    rng: Rng,
}

impl OracleSource {
    /// `truth` is the generated sequence starting at generation index 0 (context position `prompt_len`).
    pub fn new(
        truth: Vec<u32>,
        prompt_len: usize,
        wrong: f32,
        valid_vocab: u32,
        max_draft: usize,
        seed: u64,
    ) -> Self {
        assert!(valid_vocab > 1, "valid_vocab must be > 1 for corruption");
        Self {
            truth,
            prompt_len,
            wrong: wrong.clamp(0.0, 1.0),
            valid_vocab,
            max_draft: max_draft.max(1),
            rng: Rng::new(seed),
        }
    }
}

impl ChainSource for OracleSource {
    fn max_draft(&self) -> usize {
        self.max_draft
    }

    fn on_begin(&mut self, prompt_len: usize) {
        self.prompt_len = prompt_len;
    }

    fn propose(&mut self, _root: u32, anchor: u64, m: usize) -> Vec<u32> {
        let n = m.min(self.max_draft);
        // `root` sits at `anchor`; the drafts are at `anchor + 1 ..= anchor + n`.
        let gen_start = (anchor as usize).saturating_sub(self.prompt_len) + 1;
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            let idx = gen_start + j;
            let true_tok = self.truth.get(idx).copied().unwrap_or(0);
            let corrupt =
                self.wrong >= 1.0 || (self.wrong > 0.0 && self.rng.unit() < f64::from(self.wrong));
            let tok = if corrupt {
                let mut alt = (self.rng.next_u64() % u64::from(self.valid_vocab)) as u32;
                if alt == true_tok {
                    alt = (alt + 1) % self.valid_vocab;
                }
                alt
            } else {
                true_tok
            };
            out.push(tok);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_cuts_to_m_and_records_calls() {
        let mut s = ScriptedSource::new(vec![vec![10, 11, 12, 13], vec![20, 21]]);
        assert_eq!(s.propose(5, 100, 2), vec![10, 11]);
        assert_eq!(s.propose(11, 102, 7), vec![20, 21]);
        assert_eq!(s.propose(21, 104, 7), Vec::<u32>::new());
        assert_eq!(s.calls, vec![(5, 100, 2), (11, 102, 7), (21, 104, 7)]);
    }

    #[test]
    fn oracle_exact_and_always_wrong() {
        let truth = vec![10, 20, 30, 40, 50];
        let mut exact = OracleSource::new(truth.clone(), 5, 0.0, 100, 7, 1);
        // root is truth[0] at anchor=5 -> drafts are truth[1..4]
        assert_eq!(exact.propose(10, 5, 3), vec![20, 30, 40]);

        let mut wrong = OracleSource::new(truth.clone(), 5, 1.0, 100, 7, 2);
        let got = wrong.propose(10, 5, 3);
        assert_eq!(got.len(), 3);
        for (g, t) in got.iter().zip(&truth[1..4]) {
            assert_ne!(g, t);
            assert!(*g < 100);
        }
    }

    #[test]
    fn random_source_is_deterministic_and_in_bounds() {
        let mut a = RandomSource::new(42, 17, 7);
        let mut b = RandomSource::new(42, 17, 7);
        let ca = a.propose(0, 0, 5);
        let cb = b.propose(0, 0, 5);
        assert_eq!(ca, cb);
        assert_eq!(ca.len(), 5);
        assert!(ca.iter().all(|&id| id < 17));
    }
}
