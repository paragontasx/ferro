//! Clean-room pure-Rust reference oracle for EXL3 and EXLR8 trellis quantization.

pub mod codebook;
pub mod hadamard;
pub mod project;
pub mod tile;

pub use codebook::{
    Codebook, MCG_MULT, MUL1_MULT, decode_codeword_e4m3_bits, decode_codeword_f16, decode_mcg_f16,
    decode_mul1_f16, e4m3_bits_to_f16, f16_to_e4m3_bits,
};
pub use hadamard::{INV_SQRT_128, hadamard128_blocks_f64, hadamard128_in_place_f64};
pub use project::{project_f16_xrot_f64, project_f64, reconstruct_public_weight_f64};
pub use tile::{
    decode_matrix_inner_f16, decode_matrix_inner_t_e4m3, decode_tile_f16, extract_codeword,
    slot_to_rc,
};

/// Deterministic SplitMix64 PRNG for synthetic test generation.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    pub fn next_f64_unit(&mut self) -> f64 {
        // Uniform in (0, 1].
        let top = (self.next_u64() >> 11) + 1;
        (top as f64) / ((1u64 << 53) as f64)
    }

    pub fn normal_f64(&mut self) -> f64 {
        // Box-Muller transform.
        let u1 = self.next_f64_unit();
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}
