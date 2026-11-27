//! Emit deterministic JSON golden test vectors for cross-language verification against
//! `tools/hrnax/` (`PLAN-hrnax-H1.md` §2 H1.1 & H1.3).

use hrnax_ref::{
    DEFAULT_SIGN_SEED, Inkling2Arch, PackOptions, SplitMix64, dequant_row_i4, dequant_row_i8,
    encode_f16_le, full_row_inv_rotate_f64, full_row_rotate_f64, matmul_row_f64, pack_i4_le,
    pack_u2_le, quantize_row_i4, quantize_row_i4_clipped, quantize_row_i8, resident_budget,
    rms_hfull_f16, rms_hfull_f64, row_mid_riser_scalar_f64, tensor_signs_f64,
};
use serde_json::json;

fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn main() {
    let sign_cases: Vec<_> = [
        ("model.llm.layers.0.attn.in", 128usize),
        ("model.llm.layers.5.attn.q_in", 2304usize),
        ("model.llm.layers.20.mlp.experts.down.0", 1152usize),
        ("model.llm.layers.0.attn.wo_ud", 3072usize),
    ]
    .iter()
    .map(|&(name, len)| {
        let signs = tensor_signs_f64(name, len, DEFAULT_SIGN_SEED);
        let packed_bits: Vec<u8> = signs.iter().map(|&v| u8::from(v < 0.0)).collect();
        json!({
            "name": name,
            "seed": DEFAULT_SIGN_SEED,
            "len": len,
            "neg_bits_hex": to_hex(&packed_bits),
            "head_signs": &signs[..16],
        })
    })
    .collect();

    let mut k_cases = Vec::new();
    for (idx, &k) in [128usize, 1152, 2304, 3072].iter().enumerate() {
        let mut rng = SplitMix64::new(0x4831_0000 + idx as u64);
        let m = 2usize;
        let n = 4usize;
        let eps = 1e-6f64;

        let x: Vec<f64> = (0..m * k).map(|_| rng.normal_f64() * 0.75).collect();
        let rms_w: Vec<f64> = (0..k).map(|_| 1.0 + 0.1 * rng.normal_f64()).collect();
        let su_inv: Vec<f64> = (0..k)
            .map(|_| {
                let sgn = if (rng.next_u64() >> 63) == 1 {
                    -1.0
                } else {
                    1.0
                };
                sgn * (0.5 + rng.uniform_f64())
            })
            .collect();
        let mut w: Vec<f64> = (0..n * k).map(|_| rng.normal_f64() * 0.08).collect();
        // Inject explicit zeros and edge values on row 0 to stress tie-breaking parity!
        w[0] = 0.0;
        w[1] = -0.0;

        let mut x_rot_direct = x.clone();
        full_row_rotate_f64(&mut x_rot_direct, k);
        let mut x_roundtrip = x_rot_direct.clone();
        full_row_inv_rotate_f64(&mut x_roundtrip, k);
        let c_direct = row_mid_riser_scalar_f64(&x_rot_direct, m, k);

        let (rms_y_f64, rms_c_f64) = rms_hfull_f64(&x, &rms_w, &su_inv, m, k, eps);
        let (rms_y_f16_bits, rms_y_f16_f64, rms_c_f16) =
            rms_hfull_f16(&x, &rms_w, &su_inv, m, k, eps);
        let rms_y_f16_bytes: Vec<u8> = rms_y_f16_bits
            .iter()
            .flat_map(|b| b.to_le_bytes())
            .collect();

        let mut w_rot = w.clone();
        full_row_rotate_f64(&mut w_rot, k);

        let (q8, s8_f32) = quantize_row_i8(&w_rot, n, k);
        let s8_f64: Vec<f64> = s8_f32.iter().map(|&v| f64::from(v)).collect();
        let q8_bytes: Vec<u8> = q8.iter().map(|&v| v as u8).collect();
        let y8 = matmul_row_f64(&rms_y_f16_f64, &q8, &s8_f64, m, n, k);
        let w8_deq = dequant_row_i8(&q8, &s8_f64, n, k);

        let (q4, s4_f32) = quantize_row_i4(&w_rot, n, k);
        let s4_f64: Vec<f64> = s4_f32.iter().map(|&v| f64::from(v)).collect();
        let q4_packed = pack_i4_le(&q4);
        let y4 = matmul_row_f64(&rms_y_f16_f64, &q4, &s4_f64, m, n, k);
        let w4_deq = dequant_row_i4(&q4_packed, &s4_f64, n, k);

        let h_diag: Vec<f64> = (0..k).map(|_| 0.25 + rng.uniform_f64() * 2.0).collect();
        let (q4c, s4c_f32) = quantize_row_i4_clipped(&w_rot, Some(&h_diag), n, k, 36);
        let s4c_f64: Vec<f64> = s4c_f32.iter().map(|&v| f64::from(v)).collect();
        let q4c_packed = pack_i4_le(&q4c);
        let y4c = matmul_row_f64(&rms_y_f16_f64, &q4c, &s4c_f64, m, n, k);

        let u2_vals: Vec<u8> = (0..32).map(|i| (i % 4) as u8).collect();
        let u2_packed = pack_u2_le(&u2_vals);

        k_cases.push(json!({
            "m": m,
            "n": n,
            "k": k,
            "eps": eps,
            "x": x,
            "rms_w": rms_w,
            "su_inv": su_inv,
            "w": w,
            "w_rot": w_rot,
            "x_rot_direct": x_rot_direct,
            "x_roundtrip": x_roundtrip,
            "c_direct": c_direct,
            "rms_hfull_y_f64": rms_y_f64,
            "rms_hfull_c_f64": rms_c_f64,
            "rms_hfull_y_f16_hex": to_hex(&rms_y_f16_bytes),
            "rms_hfull_c_f16": rms_c_f16,
            "t8": {
                "q_hex": to_hex(&q8_bytes),
                "s_f16_hex": to_hex(&encode_f16_le(&s8_f64)),
                "s_f64": s8_f64,
                "dequant_head": &w8_deq[..16],
                "y_matmul_f64": y8,
            },
            "t4": {
                "packed_hex": to_hex(&q4_packed),
                "s_f16_hex": to_hex(&encode_f16_le(&s4_f64)),
                "s_f64": s4_f64,
                "dequant_head": &w4_deq[..16],
                "y_matmul_f64": y4,
            },
            "t4_clipped": {
                "h_diag": h_diag,
                "clip_steps": 36,
                "packed_hex": to_hex(&q4c_packed),
                "s_f16_hex": to_hex(&encode_f16_le(&s4c_f64)),
                "s_f64": s4c_f64,
                "y_matmul_f64": y4c,
            },
            "u2_vals": u2_vals,
            "u2_packed_hex": to_hex(&u2_packed),
        }));
    }

    let arch = Inkling2Arch::mini();
    let payload = json!({
        "format": "hrnax-v1-golden-vectors",
        "default_sign_seed": DEFAULT_SIGN_SEED,
        "sign_cases": sign_cases,
        "k_cases": k_cases,
        "inkling2_mini_budgets": {
            "default": resident_budget(&arch, &PackOptions::default()),
            "t8_20_23": resident_budget(&arch, &PackOptions {
                t8_expert_layers: vec![20, 21, 22, 23],
                ..Default::default()
            }),
            "int8_embed": resident_budget(&arch, &PackOptions {
                int8_embed: true,
                ..Default::default()
            }),
        },
    });
    println!("{}", serde_json::to_string(&payload).unwrap());
}
