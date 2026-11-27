//! The twin's context ring (E6 §5.3, notes §3.5): per layer, the K and V rows of a contiguous run of committed
//! positions `[base, base + len)`, at most `sliding_window − 1` of them. An entry is a function of one token's taps
//! and position, so a ring shorter than the history is never wrong, only less informed.

use std::collections::VecDeque;

/// One committed token's K and V for every layer: `[layer] → (k [kv_width], v [kv_width])`.
pub type Entry = Vec<(Vec<f32>, Vec<f32>)>;

#[derive(Clone, Debug)]
pub struct Ring {
    cap: usize,
    base: u64,
    rows: VecDeque<Entry>,
}

impl Ring {
    /// A ring keeping at most `cap` positions (`sliding_window − 1`).
    pub fn new(cap: usize) -> Ring {
        assert!(cap >= 1, "ring capacity 0");
        Ring {
            cap,
            base: 0,
            rows: VecDeque::new(),
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The oldest position held.
    pub fn base(&self) -> u64 {
        self.base
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// One past the newest position held (`base` when empty).
    pub fn end(&self) -> u64 {
        self.base + self.rows.len() as u64
    }

    /// Append the entry of position `pos`. A position that does not continue the run (a gap, or a rewind after a
    /// restore) starts a new run at `pos`. The oldest row is dropped past the capacity.
    pub fn push(&mut self, pos: u64, entry: Entry) {
        if self.rows.is_empty() || pos != self.end() {
            self.rows.clear();
            self.base = pos;
        }
        self.rows.push_back(entry);
        if self.rows.len() > self.cap {
            self.rows.pop_front();
            self.base += 1;
        }
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }

    /// Position `base + i`'s entry.
    pub fn get(&self, i: usize) -> &Entry {
        &self.rows[i]
    }
}
