//! Rate validation for EXL3 and EXLR8 trellis tensors (`n` even in `16..=128`, `K = n / 16`).

use std::fmt;

/// A validated EXL3 trellis bit-width rate (`trellis.shape[2] = n`, even in `16..=128`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rate {
    n: u32,
}

impl Rate {
    /// Parses `n = trellis.shape[2]` (must be even in `16..=128`).
    pub fn from_n(n: u64) -> Option<Self> {
        if (16..=128).contains(&n) && n.is_multiple_of(2) {
            Some(Self { n: n as u32 })
        } else {
            None
        }
    }

    /// Constructs an integer bit-width rate (`k` in `1..=8`).
    pub fn from_k(k: u32) -> Option<Self> {
        Self::from_n(u64::from(k) * 16)
    }

    /// Raw third dimension `n` of `[in/16, out/16, n]`.
    pub fn n(self) -> u32 {
        self.n
    }

    /// Integer bit-width `K = n / 16`, if `n` is divisible by `16`.
    pub fn int_k(self) -> Option<u32> {
        if self.n.is_multiple_of(16) {
            Some(self.n / 16)
        } else {
            None
        }
    }

    /// Fractional bits per weight (`n / 16.0`).
    pub fn k_bpw(self) -> f64 {
        f64::from(self.n) / 16.0
    }

    pub fn is_integer(self) -> bool {
        self.n.is_multiple_of(16)
    }
}

impl fmt::Display for Rate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.n.is_multiple_of(16) {
            write!(f, "{}", self.n / 16)
        } else {
            write!(f, "{:.4}", self.k_bpw())
        }
    }
}
