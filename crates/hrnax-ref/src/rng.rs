//! Deterministic `SplitMix64` PRNG and per-tensor-name sign generator reproducible identically
//! in Python without external dependencies.

/// Default domain seed (`"HRNAXV01"` in ASCII) for deterministic per-tensor rotation signs.
pub const DEFAULT_SIGN_SEED: u64 = 0x4852_4E41_5856_3031;

/// Standard 64-bit FNV-1a hash of `salt` (little-endian bytes) followed by `name` UTF-8 bytes.
pub fn fnv1a_64(name: &str, salt: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in salt.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in name.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Deterministic `SplitMix64` PRNG.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Seed from a tensor name and salt via 64-bit FNV-1a.
    pub fn from_name(name: &str, salt: u64) -> Self {
        Self(fnv1a_64(name, salt))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`, 53 random bits.
    pub fn uniform_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal sample via Box–Muller.
    pub fn normal_f64(&mut self) -> f64 {
        let u1 = 1.0 - self.uniform_f64();
        let u2 = self.uniform_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Uniform integer in `[0, n)`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// Deterministic `+1.0 / -1.0` rotation signs for tensor `name` and channel count `len`.
///
/// Bit 63 of each `SplitMix64::next_u64()` decides the sign (`1 -> -1.0`, `0 -> +1.0`).
pub fn tensor_signs_f64(name: &str, len: usize, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::from_name(name, seed);
    (0..len)
        .map(|_| {
            if (rng.next_u64() >> 63) == 1 {
                -1.0
            } else {
                1.0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_known_sequence() {
        let mut rng = SplitMix64::new(0);
        assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
        assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
    }

    #[test]
    fn signs_are_deterministic_and_balanced() {
        let a = tensor_signs_f64("model.llm.layers.0.attn.in", 2304, DEFAULT_SIGN_SEED);
        let b = tensor_signs_f64("model.llm.layers.0.attn.in", 2304, DEFAULT_SIGN_SEED);
        let c = tensor_signs_f64("model.llm.layers.1.attn.in", 2304, DEFAULT_SIGN_SEED);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.iter().all(|&v| v == 1.0 || v == -1.0));
        let neg = a.iter().filter(|&&v| v < 0.0).count();
        assert!((1000..=1304).contains(&neg), "imbalanced signs: {neg}/2304");
    }
}
