//! Drafters and targets for tests, no model needed: a tiny seeded random drafter on a tiny target
//! ([`tiny`]), supporting both normed-embedding post-cap targets (like Inkling 2) and raw-embedding
//! uncapped targets; and a scripted drafter that proposes fixed chains ([`scripted`]) for exactness tests.

pub mod gpu;
pub mod scripted;
pub mod tiny;

pub use gpu::{TinyGpuTarget, tiny_gpu};
pub use scripted::ScriptedDrafter;
pub use tiny::{TINY_PIN, TinyTarget};

/// SplitMix64 with Box–Muller normals: the same stream on every machine.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in (0, 1].
    pub fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.unit(), self.unit());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// `mean + sd · N(0, 1)` rounded to BF16 bits (to nearest even).
    pub fn bf16(&mut self, mean: f64, sd: f64) -> u16 {
        ops::cpu::bf16_bits_from_f64(mean + sd * self.normal())
    }
}
