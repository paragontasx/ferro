//! Prompt and generation n-gram lookup drafter.
//!
//! Maintains a rolling token buffer of the active request's prompt plus generated tokens and an
//! inline 3-gram index storing the 5 most recent end positions per trigram (1 current + up to 4
//! historical occurrences). Looking up the longest backward suffix match at the tail takes < 1 µs
//! and produces zero-GPU-cost copy continuations up to 15 tokens when the model echoes code,
//! identifiers, JSON keys, or prose from context.

use std::collections::HashMap;

/// Number of recent end positions kept per 3-gram (slot 0 is newest; 1 current + 4 historical).
const POS_SLOTS: usize = 5;
/// Maximum backward suffix length checked per candidate position.
const MAX_MATCH_LEN: usize = 64;
/// Cap distinct 3-gram keys to keep per-slot host memory bounded (~2 MiB worst case).
const MAX_KEYS: usize = 65_536;

/// One lookup continuation proposed immediately after the current tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookupProposal {
    /// Continuation tokens (`1..=max_len`).
    pub tokens: Vec<u32>,
    /// Matched suffix length (`>= 3`).
    pub match_len: usize,
}

/// Rolling prompt + generation trigram index for one request slot.
#[derive(Clone, Debug, Default)]
pub struct LookupIndex {
    tokens: Vec<u32>,
    prompt_len: usize,
    trigrams: HashMap<[u32; 3], [u32; POS_SLOTS]>,
}

impl LookupIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all history (called on slot wipe).
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.prompt_len = 0;
        self.trigrams.clear();
    }

    /// Reset to a new request's full prompt (including any KV-cached prefix).
    pub fn reset(&mut self, prompt: &[u32]) {
        self.clear();
        self.prompt_len = prompt.len();
        self.tokens.reserve(prompt.len().saturating_add(256));
        self.push_slice(prompt);
    }

    /// Synchronize with the turn's generated token slice `generated` (`0..len`), pushing any
    /// newly decided tokens (including forced or plain-tick tokens) that are not yet indexed.
    pub fn sync_generated(&mut self, generated: &[u32]) {
        let have_gen = self.tokens.len().saturating_sub(self.prompt_len);
        if generated.len() > have_gen {
            self.push_slice(&generated[have_gen..]);
        }
    }

    /// Total indexed tokens (prompt + synced generated).
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Append a slice of tokens to the index.
    pub fn push_slice(&mut self, ids: &[u32]) {
        for &id in ids {
            self.push(id);
        }
    }

    /// Append one token and record its trailing 3-gram.
    pub fn push(&mut self, id: u32) {
        let idx = self.tokens.len();
        self.tokens.push(id);
        if idx >= 2 && idx <= u32::MAX as usize {
            let key = [self.tokens[idx - 2], self.tokens[idx - 1], id];
            let pos = idx as u32;
            if let Some(slots) = self.trigrams.get_mut(&key) {
                if slots[0] != pos {
                    for s in (1..POS_SLOTS).rev() {
                        slots[s] = slots[s - 1];
                    }
                    slots[0] = pos;
                }
            } else if self.trigrams.len() < MAX_KEYS {
                let mut slots = [u32::MAX; POS_SLOTS];
                slots[0] = pos;
                self.trigrams.insert(key, slots);
            }
        }
    }

    /// Propose up to `max_len` continuation tokens matching the longest recent suffix ending at the
    /// last indexed token (minimum suffix match length = 3).
    pub fn propose(&self, max_len: usize) -> Option<LookupProposal> {
        if max_len == 0 || self.tokens.len() < 4 {
            return None;
        }
        let tail = self.tokens.len() - 1;
        let key = [
            self.tokens[tail - 2],
            self.tokens[tail - 1],
            self.tokens[tail],
        ];
        let slots = self.trigrams.get(&key)?;

        let mut best_pos: Option<usize> = None;
        let mut best_mlen: usize = 0;

        for &raw in slots {
            if raw == u32::MAX {
                continue;
            }
            let pos = raw as usize;
            // Require at least one token strictly after `pos` before `tail` (so `pos + 1 <= tail`).
            if pos >= tail || pos < 2 {
                continue;
            }
            // Already know last 3 tokens match (`pos-2..=pos` == `tail-2..=tail`); extend backward.
            let max_back = (pos + 1).min(MAX_MATCH_LEN);
            let mut mlen = 3usize;
            while mlen < max_back && self.tokens[pos - mlen] == self.tokens[tail - mlen] {
                mlen += 1;
            }
            // Prefer strictly longer matches; slots are newest-first so ties naturally favor recency.
            if mlen > best_mlen {
                best_mlen = mlen;
                best_pos = Some(pos);
            }
        }

        let pos = best_pos?;
        let avail = (tail - pos).min(max_len);
        if avail == 0 {
            return None;
        }
        let tokens = self.tokens[pos + 1..pos + 1 + avail].to_vec();
        Some(LookupProposal {
            tokens,
            match_len: best_mlen,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_basic_trigram_continuation() {
        let mut idx = LookupIndex::new();
        idx.reset(&[10, 20, 30, 40, 50, 60, 1, 2, 10, 20, 30]);
        let prop = idx.propose(8).expect("match");
        assert_eq!(prop.match_len, 3);
        assert_eq!(prop.tokens, vec![40, 50, 60, 1, 2, 10, 20, 30]);
    }

    #[test]
    fn prefers_longer_match_over_more_recent_short_match() {
        let mut idx = LookupIndex::new();
        // Long match [1, 2, 3, 4, 5] followed by [99, 98] early in prompt,
        // short match [3, 4, 5] followed by [77, 76] later in prompt.
        idx.reset(&[
            1, 2, 3, 4, 5, 99, 98, 50, 51, 3, 4, 5, 77, 76, 60, 1, 2, 3, 4, 5,
        ]);
        let prop = idx.propose(2).expect("match");
        assert_eq!(prop.match_len, 5);
        assert_eq!(prop.tokens, vec![99, 98]);
    }

    #[test]
    fn breaks_equal_length_ties_by_recency() {
        let mut idx = LookupIndex::new();
        idx.reset(&[10, 20, 30, 100, 101, 7, 10, 20, 30, 200, 201, 8, 10, 20, 30]);
        let prop = idx.propose(2).expect("match");
        assert_eq!(prop.match_len, 3);
        assert_eq!(prop.tokens, vec![200, 201]);
    }

    #[test]
    fn sync_generated_tracks_prompt_and_output_incrementally() {
        let mut idx = LookupIndex::new();
        idx.reset(&[5, 6, 7, 8, 9, 10]);
        idx.sync_generated(&[100, 5, 6, 7]);
        let prop = idx.propose(3).expect("match from prompt");
        assert_eq!(prop.match_len, 3);
        assert_eq!(prop.tokens, vec![8, 9, 10]);

        // Re-sync with same prefix + more generated tokens; matches earlier generated tokens too.
        idx.sync_generated(&[100, 5, 6, 7, 42, 43, 44, 100, 5, 6, 7]);
        let prop2 = idx.propose(3).expect("longer match from generated");
        assert_eq!(prop2.match_len, 4);
        assert_eq!(prop2.tokens, vec![42, 43, 44]);
    }

    #[test]
    fn handles_empty_short_and_zero_max_len() {
        let mut idx = LookupIndex::new();
        assert_eq!(idx.propose(4), None);
        idx.reset(&[1, 2, 3]);
        assert_eq!(idx.propose(4), None);
        idx.push(4);
        assert_eq!(idx.propose(0), None);
    }
}
