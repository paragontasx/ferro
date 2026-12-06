//! Unit tests for clean-room `exl3-ref`.

use half::f16;
use sha2::{Digest, Sha256};

use exl3_ref::{
    Codebook, SplitMix64, decode_codeword_e4m3_bits, decode_mcg_f16, decode_mul1_f16,
    e4m3_bits_to_f16, project_f64, reconstruct_public_weight_f64, slot_to_rc,
};

fn to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        write!(&mut s, "{b:02x}").unwrap();
    }
    s
}

#[test]
fn golden_mul1_and_mcg_tables_sha256() {
    let mut mul1_bytes = Vec::with_capacity(65536 * 2);
    let mut mcg_bytes = Vec::with_capacity(65536 * 2);
    for cw in 0u32..=65535u32 {
        mul1_bytes.extend_from_slice(&decode_mul1_f16(cw as u16).to_bits().to_le_bytes());
        mcg_bytes.extend_from_slice(&decode_mcg_f16(cw as u16).to_bits().to_le_bytes());
    }
    let mul1_hex = to_hex(&Sha256::digest(&mul1_bytes));
    let mcg_hex = to_hex(&Sha256::digest(&mcg_bytes));
    assert_eq!(
        mul1_hex,
        "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8"
    );
    assert_eq!(
        mcg_hex,
        "95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9"
    );

    assert_eq!(decode_mul1_f16(0x0000).to_bits(), 0xC2E8);
    assert_eq!(decode_mul1_f16(0x0001).to_bits(), 0x3921);
    assert_eq!(decode_mul1_f16(0x1234).to_bits(), 0xB89E);
    assert_eq!(decode_mul1_f16(0xFFFF).to_bits(), 0xB936);

    assert_eq!(decode_mcg_f16(0x0000).to_bits(), 0x3F60);
    assert_eq!(decode_mcg_f16(0x0001).to_bits(), 0x304E);
    assert_eq!(decode_mcg_f16(0x1234).to_bits(), 0x3E0F);
    assert_eq!(decode_mcg_f16(0xFFFF).to_bits(), 0x3ACD);
}

#[test]
fn golden_e4m3_vectors() {
    let cases = [
        (0x0000u16, 0x3F60u16, 0x3F80u16, 0xC2E8u16, 0xC300u16),
        (0x0001u16, 0x304Eu16, 0x3080u16, 0x3921u16, 0x3900u16),
        (0x1234u16, 0x3E0Fu16, 0x3E00u16, 0xB89Eu16, 0xB880u16),
        (0x7FFFu16, 0x4172u16, 0x4180u16, 0x3FCAu16, 0x4000u16),
        (0x8000u16, 0xB915u16, 0xB900u16, 0xBAF2u16, 0xBB00u16),
        (0xBEEFu16, 0xC293u16, 0xC280u16, 0x3124u16, 0x3100u16),
        (0xFFFFu16, 0x3ACDu16, 0x3B00u16, 0xB936u16, 0xB900u16),
    ];
    for (cw, mcg_v, mcg_e4m3, mul1_v, mul1_e4m3) in cases {
        assert_eq!(decode_mcg_f16(cw).to_bits(), mcg_v, "mcg cw={cw:#x}");
        assert_eq!(
            e4m3_bits_to_f16(decode_codeword_e4m3_bits(Codebook::McgE4m3, cw)).to_bits(),
            mcg_e4m3,
            "mcg e4m3 cw={cw:#x}"
        );
        assert_eq!(decode_mul1_f16(cw).to_bits(), mul1_v, "mul1 cw={cw:#x}");
        assert_eq!(
            e4m3_bits_to_f16(decode_codeword_e4m3_bits(Codebook::Mul1E4m3, cw)).to_bits(),
            mul1_e4m3,
            "mul1 e4m3 cw={cw:#x}"
        );
    }
}

#[test]
fn slot_to_rc_is_bijection() {
    let mut seen = [false; 256];
    for t in 0..256 {
        let (r, c) = slot_to_rc(t);
        assert!(r < 16 && c < 16);
        let idx = r * 16 + c;
        assert!(!seen[idx], "duplicate (r, c) at slot {t}");
        seen[idx] = true;
    }
    assert!(seen.iter().all(|&x| x));
}

#[test]
fn project_f64_matches_reconstructed_weight_all_rates_and_codebooks() {
    let mut rng = SplitMix64::new(0x5EED_CAFE_1234);
    let in_f = 256;
    let out_f = 256;
    let m = 3;

    let suh: Vec<f16> = (0..in_f)
        .map(|_| f16::from_f32(if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 }))
        .collect();
    let svh: Vec<f16> = (0..out_f)
        .map(|_| f16::from_f32(if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 }))
        .collect();
    let x: Vec<f64> = (0..m * in_f).map(|_| rng.normal_f64() * 0.5).collect();

    for cb in [
        Codebook::Mul1,
        Codebook::Mcg,
        Codebook::Mul1E4m3,
        Codebook::McgE4m3,
    ] {
        for k in [2usize, 3, 4, 5, 6, 8] {
            let n = k * 16;
            let num_u16 = (in_f / 16) * (out_f / 16) * n;
            let trellis: Vec<u16> = (0..num_u16).map(|_| rng.next_u32() as u16).collect();
            let w = reconstruct_public_weight_f64(&trellis, in_f, out_f, n, cb, &suh, &svh);
            let y_proj = project_f64(&x, m, in_f, out_f, &trellis, n, cb, &suh, &svh);

            let mut max_diff = 0.0f64;
            for r in 0..m {
                for c in 0..out_f {
                    let mut dot = 0.0f64;
                    for i in 0..in_f {
                        dot += x[r * in_f + i] * w[i * out_f + c];
                    }
                    let d = (y_proj[r * out_f + c] - dot).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
            }
            assert!(max_diff < 1e-11, "cb={cb:?} K={k} max_diff={max_diff:.3e}");
        }
    }
}
