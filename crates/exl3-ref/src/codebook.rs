//! Clean-room codebook decoders (`mul1`, `mcg`, and their FP8 E4M3FN rounded EXLR8 variants).

use half::f16;

/// Multiplier constant for the `mul1` EXL3 codebook.
pub const MUL1_MULT: u32 = 0x83DC_D12D;
/// Multiplier constant for the `mcg` EXL3 codebook.
pub const MCG_MULT: u32 = 0xCBAC_1FED;

/// Supported trellis codebooks for EXL3 and EXLR8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codebook {
    Mul1 = 0,
    Mcg = 1,
    Mul1E4m3 = 2,
    McgE4m3 = 3,
}

impl Codebook {
    pub fn as_i32(self) -> i32 {
        self as i32
    }

    pub fn is_e4m3(self) -> bool {
        matches!(self, Codebook::Mul1E4m3 | Codebook::McgE4m3)
    }

    pub fn is_mcg(self) -> bool {
        matches!(self, Codebook::Mcg | Codebook::McgE4m3)
    }
}

/// Decodes a 16-bit codeword using the `mul1` codebook to an IEEE-754 binary16 value.
#[inline]
pub fn decode_mul1_f16(cw: u16) -> f16 {
    let m = u32::from(cw).wrapping_mul(MUL1_MULT);
    let sum = (m & 0xFF) + ((m >> 8) & 0xFF) + ((m >> 16) & 0xFF) + (m >> 24);
    let h = f16::from_bits((0x6400 + sum) as u16);
    let c = f16::from_bits(0x1EEE).to_f32();
    let d = f16::from_bits(0xC931).to_f32();
    f16::from_f32(h.to_f32().mul_add(c, d))
}

/// Decodes a 16-bit codeword using the `mcg` codebook to an IEEE-754 binary16 value.
#[inline]
pub fn decode_mcg_f16(cw: u16) -> f16 {
    let m = u32::from(cw).wrapping_mul(MCG_MULT);
    let p = 0x3B60_3B60 ^ (m & 0x8FFF_8FFF);
    let lo = f16::from_bits(p as u16).to_f32();
    let hi = f16::from_bits((p >> 16) as u16).to_f32();
    f16::from_f32(lo + hi)
}

/// Rounds an IEEE binary16 value to FP8 E4M3FN bits (round-to-nearest-even, saturating at +-448.0).
#[inline]
pub fn f16_to_e4m3_bits(v: f16) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 15) as u8) << 7;
    let exp_f16 = ((bits >> 10) & 0x1F) as i32;
    let mant_f16 = (bits & 0x3FF) as u32;

    if exp_f16 == 31 {
        if mant_f16 != 0 {
            return sign | 0x7F;
        }
        return sign | 0x7E;
    }

    if exp_f16 == 0 && mant_f16 == 0 {
        return sign;
    }

    // Reconstruct exact significand `sig` in bits [0..=10] and binary exponent `e` such that
    // |v| = sig * 2^(e - 10).
    let (mut sig, mut e) = if exp_f16 == 0 {
        let lz = mant_f16.leading_zeros() as i32 - 21; // mant_f16 is 10 bits, bit 10 is index 21 from MSB
        (mant_f16 << lz, 1 - 15 - lz)
    } else {
        (0x400 | mant_f16, exp_f16 - 15)
    };

    // Target E4M3FN has bias 7 and 3 explicit mantissa bits.
    let mut e4m3_exp = e + 7;
    if e4m3_exp <= 0 {
        // Subnormal in E4M3FN: |v| quantized in units of 2^-9, so shift right by (10 - (e + 9)) = 1 - e - 9? Wait:
        // value = sig * 2^(e - 10) = (sig * 2^(e - 1)) * 2^-9.
        // We need shift right by `1 - e` relative to 2^-9 units.
        // Check: for e = -7 (e4m3_exp = 0), sig = 0x400 = 1024 -> 1024 * 2^-17 = 1.0 * 2^-7 = 8 * 2^-10 = 4 * 2^-9? No:
        // 2^-6 = 8 * 2^-9; min normal in E4M3 is 2^-6 (e = -6, e4m3_exp = 1).
        // Let's use shift = (1 - e4m3_exp) + 7 = 8 - e4m3_exp:
        // Wait: at e = -6 (e4m3_exp = 1), value = sig * 2^-16 = (sig >> 7) * 2^-9. Here shift = 7 = 8 - 1!
        let shift = (8 - e4m3_exp) as u32;
        if shift >= 13 {
            return sign;
        }
        let shifted = sig >> shift;
        let rem = sig & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let round_up = rem > half || (rem == half && (shifted & 1) != 0);
        let q = shifted + u32::from(round_up);
        if q >= 8 {
            // Rounded up to min normal (exp = 1, mant = 0).
            return sign | 0x08;
        }
        return sign | (q as u8);
    }

    // Normal in E4M3FN: round 10-bit f16 mantissa to 3 bits (drop lower 7 bits).
    let round_bits = sig & 0x7F;
    let mant3 = (sig >> 7) & 0x7;
    let round_up = round_bits > 0x40 || (round_bits == 0x40 && (mant3 & 1) != 0);
    sig = mant3 + u32::from(round_up);
    if sig == 8 {
        sig = 0;
        e += 1;
        e4m3_exp += 1;
    }

    // Clamp to max finite E4M3FN (exp = 15, mant = 6 => 448.0).
    if e4m3_exp > 15 || (e4m3_exp == 15 && sig >= 7) {
        return sign | 0x7E;
    }
    let _ = e;
    sign | ((e4m3_exp as u8) << 3) | (sig as u8)
}

/// Converts FP8 E4M3FN bits to the exact IEEE binary16 value.
#[inline]
pub fn e4m3_bits_to_f16(b: u8) -> f16 {
    let sign = u16::from(b >> 7) << 15;
    let exp = (b >> 3) & 0xF;
    let mant = b & 0x7;
    if exp == 15 && mant == 7 {
        return f16::from_bits(sign | 0x7E00);
    }
    if exp == 0 {
        if mant == 0 {
            return f16::from_bits(sign);
        }
        let val = f32::from(mant) * (1.0 / 512.0);
        return f16::from_f32(if (b & 0x80) != 0 { -val } else { val });
    }
    let f16_exp = u16::from(exp) + 8;
    let f16_mant = u16::from(mant) << 7;
    f16::from_bits(sign | (f16_exp << 10) | f16_mant)
}

/// Decodes a 16-bit codeword under `cb` and returns the effective `f16` value.
#[inline]
pub fn decode_codeword_f16(cb: Codebook, cw: u16) -> f16 {
    match cb {
        Codebook::Mul1 => decode_mul1_f16(cw),
        Codebook::Mcg => decode_mcg_f16(cw),
        Codebook::Mul1E4m3 => e4m3_bits_to_f16(f16_to_e4m3_bits(decode_mul1_f16(cw))),
        Codebook::McgE4m3 => e4m3_bits_to_f16(f16_to_e4m3_bits(decode_mcg_f16(cw))),
    }
}

/// Decodes a 16-bit codeword under `cb` and rounds to FP8 E4M3FN bits.
#[inline]
pub fn decode_codeword_e4m3_bits(cb: Codebook, cw: u16) -> u8 {
    let v = match cb {
        Codebook::Mul1 | Codebook::Mul1E4m3 => decode_mul1_f16(cw),
        Codebook::Mcg | Codebook::McgE4m3 => decode_mcg_f16(cw),
    };
    f16_to_e4m3_bits(v)
}
