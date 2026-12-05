//! Gate C0b — Multiply-Free Trellis Silicon Probe on Apple M5 Max (from scratch, 2026-12-05).
//!
//! Tests whether dropping ALL integer multiplies breaks the ~895 Gw/s M5 Max trellis decode wall:
//!   - Direct-L1 V=1 (L=10 [2 KiB] & L=12 [8 KiB], 1 load/w, device L1 vs TG SRAM)
//!   - Direct-L1 V=2 (L=10 [4 KiB] & L=11 [8 KiB], 0.5 load/w, device L1 vs TG SRAM)
//!   - Direct-L1 V=4 (L=10 [8 KiB], 0.25 load/w, device L1 vs TG SRAM)
//!   - SWAR Zero-Mul GF(2)-TwoDice (L=14, 128 B 1-cacheline constant LUT)
//!   - Clean T4 zero-mul IEEE-754 bit-magic reference (same 8-sublane loop)

mod common;

use gpu_rt::{Arg, Backend, Elem, Instance, KernelDef, Lang, Launch, MetalBackend, TemplateValue, View};
use hrnax_ref::{SplitMix64, encode_f16_le, f16_round_f64};

const WARMUP: usize = 5;
const ITERS: usize = 35;

const C0B_HELPERS_MSL: &str = include_str!("cptc_c0b/c0b_helpers.metal");
const C0B_DECODE_MSL: &str = include_str!("cptc_c0b/c0b_decode.metal");

const C0B_TBL63_I8: [i8; 63] = [
    -127, -109, -99, -91, -85, -79, -75, -70, -66, -62, -59, -55, -52, -49, -46, -43, -40, -38,
    -35, -32, -30, -27, -24, -22, -19, -17, -14, -11, -9, -6, -3, 0, 3, 6, 9, 11, 14, 17, 19, 22,
    24, 27, 30, 32, 35, 38, 40, 43, 46, 49, 52, 55, 59, 62, 66, 70, 75, 79, 85, 91, 99, 109, 127,
];
const C0B_MU: [usize; 16] = [19, 7, 28, 11, 3, 24, 14, 29, 6, 21, 12, 27, 1, 18, 30, 9];
const C0B_MV: [usize; 16] = [10, 25, 4, 22, 31, 8, 17, 2, 26, 13, 20, 5, 23, 15, 0, 28];

fn def_c0b() -> KernelDef {
    KernelDef {
        name: "cptc_c0b_decode",
        lang: Lang::Msl,
        header: C0B_HELPERS_MSL.into(),
        body: C0B_DECODE_MSL.into(),
        inputs: vec!["x", "w", "s", "lut", "lut_i8", "n_dim"],
        outputs: vec!["out"],
    }
}

fn rand_bytes(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut i = 0;
    while i < len {
        let v = rng.next_u64().to_le_bytes();
        let take = (len - i).min(8);
        out[i..i + take].copy_from_slice(&v[..take]);
        i += take;
    }
    out
}

fn rand_scales_f64(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| f16_round_f64(0.0005 + 0.002 * ((rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64)))
        .collect()
}

fn rand_lut_i8_and_f64(rng: &mut SplitMix64, len: usize) -> (Vec<u8>, Vec<f64>) {
    let mut raw = Vec::with_capacity(len);
    let mut vals = Vec::with_capacity(len);
    for _ in 0..len {
        let v = (rng.normal_f64() * 36.0).round().clamp(-127.0, 127.0) as i8;
        raw.push(v as u8);
        vals.push(f64::from(v));
    }
    (raw, vals)
}

#[allow(clippy::too_many_arguments)]
fn oracle_v4_2stage_f64(
    x_f64: &[f64],
    raw: &[u8],
    s_f64: &[f64],
    lut_f64: &[f64],
    n: usize,
    k: usize,
    b_bits: usize,
    l_bits: usize,
) -> Vec<f64> {
    // Interleaved per-sublane layout:
    //   b_bits == 4 (2.0+2.0): each sublane s in 0..8 holds 8B hi + 8B lo -> deinterleave to 64B hi + 64B lo
    //   b_bits == 3 (1.5+1.5): each sublane s in 0..8 holds 6B hi + 6B lo -> deinterleave to 48B hi + 48B lo
    let row_bytes = k * b_bits / 8;
    let blk256_bytes = 32 * b_bits;
    let sub_stage_bytes = if b_bits == 4 { 8usize } else { 6usize };
    let fresh_step = if b_bits == 4 { 8usize } else { 6usize };
    let stage_blk_bytes = 8 * sub_stage_bytes;
    let stage_bits = stage_blk_bytes * 8;
    let alpha = 0.3125f64;

    let mut out = vec![0.0f64; n];
    let mut hi_blk = vec![0u8; stage_blk_bytes];
    let mut lo_blk = vec![0u8; stage_blk_bytes];
    for ni in 0..n {
        let mut sum_hi = 0.0f64;
        let mut sum_lo = 0.0f64;
        for blk in 0..(k / 256) {
            let b_slice = &raw[ni * row_bytes + blk * blk256_bytes..ni * row_bytes + (blk + 1) * blk256_bytes];
            for sl in 0..8 {
                let src = &b_slice[sl * 2 * sub_stage_bytes..(sl + 1) * 2 * sub_stage_bytes];
                hi_blk[sl * sub_stage_bytes..(sl + 1) * sub_stage_bytes]
                    .copy_from_slice(&src[..sub_stage_bytes]);
                lo_blk[sl * sub_stage_bytes..(sl + 1) * sub_stage_bytes]
                    .copy_from_slice(&src[sub_stage_bytes..]);
            }
            for st in 0..64 {
                let start = ((st + 1) * fresh_step + stage_bits - l_bits) % stage_bits;
                let q_hi = read_circ_bits(&hi_blk, start, l_bits);
                let q_lo = read_circ_bits(&lo_blk, start, l_bits);
                for vi in 0..4 {
                    let ki = blk * 256 + st * 4 + vi;
                    sum_hi += x_f64[ki] * lut_f64[q_hi * 4 + vi];
                    sum_lo += x_f64[ki] * lut_f64[q_lo * 4 + vi];
                }
            }
        }
        out[ni] = s_f64[ni] * (sum_hi + alpha * sum_lo);
    }
    out
}

fn read_circ_bits(bytes: &[u8], start_bit: usize, width: usize) -> usize {
    let n_bits = bytes.len() * 8;
    let mut q = 0usize;
    for m in 0..width {
        let bp = (start_bit + m) % n_bits;
        let bit = ((bytes[bp >> 3] >> (bp & 7)) & 1) as usize;
        q |= bit << m;
    }
    q
}

#[allow(clippy::too_many_arguments)]
fn oracle_direct_l1_f64(
    x_f64: &[f64],
    raw: &[u8],
    s_f64: &[f64],
    lut_f64: &[f64],
    n: usize,
    k: usize,
    b_bits: usize,
    v_width: usize,
    l_bits: usize,
) -> Vec<f64> {
    let row_bytes = k * b_bits / 8;
    let blk256_bytes = 32 * b_bits;
    let n_bits_blk = 256 * b_bits;
    let fresh_step = v_width * b_bits;
    let steps_per_blk = 256 / v_width;
    let mut out = vec![0.0f64; n];
    for ni in 0..n {
        let mut sum = 0.0f64;
        for blk in 0..(k / 256) {
            let b_slice = &raw[ni * row_bytes + blk * blk256_bytes..ni * row_bytes + (blk + 1) * blk256_bytes];
            for st in 0..steps_per_blk {
                let start = ((st + 1) * fresh_step + n_bits_blk - l_bits) % n_bits_blk;
                let q = read_circ_bits(b_slice, start, l_bits);
                for vi in 0..v_width {
                    let ki = blk * 256 + st * v_width + vi;
                    sum += x_f64[ki] * lut_f64[q * v_width + vi];
                }
            }
        }
        out[ni] = s_f64[ni] * sum;
    }
    out
}

fn oracle_swar_gf2_f64(
    x_f64: &[f64],
    raw: &[u8],
    s_f64: &[f64],
    n: usize,
    k: usize,
    b_bits: usize,
) -> Vec<f64> {
    let row_bytes = k * b_bits / 8;
    let blk256_bytes = 32 * b_bits;
    let n_bits_blk = 256 * b_bits;
    let mut out = vec![0.0f64; n];
    for ni in 0..n {
        let mut sum = 0.0f64;
        for blk in 0..(k / 256) {
            let b_slice = &raw[ni * row_bytes + blk * blk256_bytes..ni * row_bytes + (blk + 1) * blk256_bytes];
            for j in 0..256 {
                let start = ((j + 1) * b_bits + n_bits_blk - 14) % n_bits_blk;
                let q = read_circ_bits(b_slice, start, 14);
                let pos = j & 15;
                let u = ((q ^ (q >> 5) ^ (q >> 9)) & 31) ^ C0B_MU[pos];
                let v = (((q >> 2) ^ (q >> 7)) & 31) ^ C0B_MV[pos];
                let w = f64::from(C0B_TBL63_I8[u + v]);
                sum += x_f64[blk * 256 + j] * w;
            }
        }
        out[ni] = s_f64[ni] * sum;
    }
    out
}

fn median_us(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    }
}

fn time_batched_us<F>(b: &MetalBackend, reps: usize, mut encode_rep: F) -> f64
where
    F: FnMut(&mut <MetalBackend as Backend>::Batch, usize),
{
    for _ in 0..WARMUP {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        b.wait(b.commit(batch)).unwrap();
    }
    let mut gpu = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        let stats = b.wait(b.commit(batch)).unwrap();
        gpu.push(stats.gpu_seconds * 1e6 / reps as f64);
    }
    median_us(gpu)
}

#[test]
fn c0b_multiply_free_parity() {
    let b = common::backend();
    let def = def_c0b();
    let mut rng = SplitMix64::new(0xC0B0_0001);
    let (k, n) = (512u32, 64u32);
    let (ku, nu) = (k as usize, n as usize);

    let x_f32 = common::rand_normal_f32(&mut rng, ku, 0.5);
    let x_f64 = common::round_elem_f64(Elem::F16, &x_f32);
    let x_v = common::upload_f32(&b, Elem::F16, &x_f32);
    let s_f64 = rand_scales_f64(&mut rng, nu);
    let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_f64));
    let (lut_i8_raw, lut_f64) = rand_lut_i8_and_f64(&mut rng, 16384);
    let lut_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&lut_f64[..4096]));
    let lut_i8_v = common::upload_bytes(&b, Elem::U8, &lut_i8_raw);

    let run_kind = |kind: i32, b_bits: i32, w_v: &View<MetalBackend>| -> Vec<f32> {
        let pipe = b
            .pipeline(
                &def,
                &Instance {
                    templates: &[
                        ("K_DIM", TemplateValue::Int(k as i32)),
                        ("B_BITS", TemplateValue::Int(b_bits)),
                        ("KIND", TemplateValue::Int(kind)),
                    ],
                    inputs: &[
                        (Elem::F16, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::F16, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .expect("compile c0b");
        let out_v = common::alloc_out(&b, Elem::F32, nu);
        let mut batch = b.begin();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &pipe,
                inputs: &[
                    Arg::Buf(&x_v),
                    Arg::Buf(w_v),
                    Arg::Buf(&s_v),
                    Arg::Buf(&lut_v),
                    Arg::Buf(&lut_i8_v),
                    Arg::scalar_i32(n as i32),
                ],
                outputs: &[&out_v],
                grid: [n.div_ceil(16) * 128, 1, 1],
                group: [128, 1, 1],
            },
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
        common::read_f32(&b, &out_v)
    };

    let cases: &[(i32, i32, i32, usize, usize)] = &[
        (0, 1, 2, 1, 10),
        (0, 1, 4, 1, 10),
        (2, 3, 2, 1, 12),
        (2, 3, 4, 1, 12),
        (4, 5, 2, 2, 10),
        (4, 5, 3, 2, 10),
        (4, 5, 4, 2, 10),
        (6, 7, 2, 2, 11),
        (6, 7, 3, 2, 11),
        (6, 7, 4, 2, 11),
        (8, 9, 2, 4, 10),
    ];

    for &(k_l1, k_tg, b_bits, v_w, l_bits) in cases {
        let raw = rand_bytes(&mut rng, nu * ku * b_bits as usize / 8);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        let want = oracle_direct_l1_f64(&x_f64, &raw, &s_f64, &lut_f64, nu, ku, b_bits as usize, v_w, l_bits);
        let got_l1 = run_kind(k_l1, b_bits, &w_v);
        let got_tg = run_kind(k_tg, b_bits, &w_v);
        let rel = common::rel_rms(&got_l1, &want);
        assert!(
            rel <= 1e-3,
            "Direct-L1 V={v_w} L={l_bits} K={b_bits} rel_rms={rel:.3e} > 1e-3"
        );
        let bits_l1: Vec<u32> = got_l1.iter().map(|v| v.to_bits()).collect();
        let bits_tg: Vec<u32> = got_tg.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits_l1, bits_tg, "0-ULP mismatch L1 vs TG for V={v_w} L={l_bits} K={b_bits}");
    }

    // SWAR GF(2)-TwoDice parity (K=2 and K=4)
    for &b_bits in &[2i32, 4] {
        let raw = rand_bytes(&mut rng, nu * ku * b_bits as usize / 8);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        let want = oracle_swar_gf2_f64(&x_f64, &raw, &s_f64, nu, ku, b_bits as usize);
        let got = run_kind(10, b_bits, &w_v);
        let rel = common::rel_rms(&got, &want);
        assert!(rel <= 1e-3, "SWAR GF(2)-TwoDice K={b_bits} rel_rms={rel:.3e} > 1e-3");
    }

    // Direct-L1 V=4 char4 (L=11, L=12) parity at K=2
    for &(kind, l_bits) in &[(12i32, 11usize), (13, 12)] {
        let raw = rand_bytes(&mut rng, nu * ku * 2 / 8);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        let want = oracle_direct_l1_f64(&x_f64, &raw, &s_f64, &lut_f64, nu, ku, 2, 4, l_bits);
        let got = run_kind(kind, 2, &w_v);
        let rel = common::rel_rms(&got, &want);
        assert!(rel <= 1e-3, "Direct-L1 V=4 char4 L={l_bits} rel_rms={rel:.3e} > 1e-3");
    }

    // 2-Stage Residual V=4 (L=10 h4, L=11 c4, L=12 c4) parity at K=3 (1.5+1.5) & K=4 (2+2)
    for &b_bits in &[3i32, 4] {
        let raw = rand_bytes(&mut rng, nu * ku * b_bits as usize / 8);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        for &(kind, l_bits) in &[(14i32, 10usize), (15, 11), (16, 12)] {
            let want = oracle_v4_2stage_f64(&x_f64, &raw, &s_f64, &lut_f64, nu, ku, b_bits as usize, l_bits);
            let got = run_kind(kind, b_bits, &w_v);
            let rel = common::rel_rms(&got, &want);
            assert!(
                rel <= 1e-3,
                "2-Stage V=4 K={b_bits} L={l_bits} rel_rms={rel:.3e} > 1e-3"
            );
        }
    }

    // Direct-L1 V=2 char2 L=12 parity at K=2, 3, 4
    for &b_bits in &[2i32, 3, 4] {
        let raw = rand_bytes(&mut rng, nu * ku * b_bits as usize / 8);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        let want = oracle_direct_l1_f64(&x_f64, &raw, &s_f64, &lut_f64, nu, ku, b_bits as usize, 2, 12);
        let got = run_kind(17, b_bits, &w_v);
        let rel = common::rel_rms(&got, &want);
        assert!(rel <= 1e-3, "Direct-L1 V=2 char2 L=12 K={b_bits} rel_rms={rel:.3e} > 1e-3");
    }

    // Apples-to-apples Multiplicative CPTC parity (K=2 and K=4)
    for &b_bits in &[2i32, 4] {
        let raw = rand_bytes(&mut rng, nu * ku * b_bits as usize / 8);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        let row_bytes = ku * b_bits as usize / 8;
        let blk256_bytes = 32 * b_bits as usize;
        let n_bits_blk = 256 * b_bits as usize;
        let mut want = vec![0.0f64; nu];
        for ni in 0..nu {
            let mut sum = 0.0f64;
            for blk in 0..(ku / 256) {
                let bs = &raw[ni * row_bytes + blk * blk256_bytes..ni * row_bytes + (blk + 1) * blk256_bytes];
                for j in 0..256 {
                    let start = ((j + 1) * b_bits as usize + n_bits_blk - 16) % n_bits_blk;
                    let q = read_circ_bits(bs, start, 16) as u16;
                    let u = (q.wrapping_mul(0xC8B5) >> 11) as usize;
                    let v = (q.wrapping_mul(0x35B5) >> 11) as usize;
                    sum += x_f64[blk * 256 + j] * f64::from(C0B_TBL63_I8[u + v]);
                }
            }
            want[ni] = s_f64[ni] * sum;
        }
        let got = run_kind(18, b_bits, &w_v);
        let rel = common::rel_rms(&got, &want);
        assert!(rel <= 1e-3, "CPTC mul baseline K={b_bits} rel_rms={rel:.3e} > 1e-3");
    }
}

#[test]
#[ignore = "Gate C0b quiet-window M5 Max multiply-free trellis silicon probe"]
fn c0b_multiply_free_silicon_bench() {
    let b = common::backend();
    let def = def_c0b();
    let caps = b.caps();
    println!("=== Gate C0b — Multiply-Free Trellis Silicon Probe (M=1 Cold-DRAM) ===");
    println!(
        "Device: {} (arch={}, os={}.{}.{}, WARMUP={}, ITERS={})",
        caps.device_name, caps.arch_name, caps.os_version.0, caps.os_version.1, caps.os_version.2, WARMUP, ITERS
    );

    let (k, n) = (2048u32, 8192u32);
    // 32 disjoint banks: 134 MiB (K=2), 201 MiB (K=3), 269 MiB (K=4) -> 100% cold DRAM (far above M5 Max SLC)!
    let n_banks = 32usize;
    let mut rng = SplitMix64::new(0xC0B0_BE4C);
    let x_v = common::upload_f32(&b, Elem::F16, &common::rand_normal_f32(&mut rng, k as usize, 0.5));
    let out_v = common::alloc_out(&b, Elem::F32, n as usize);
    let out_banks: Vec<View<MetalBackend>> = (0..n_banks)
        .map(|_| common::alloc_out(&b, Elem::F32, n as usize))
        .collect();
    let (lut_i8_raw, lut_f64) = rand_lut_i8_and_f64(&mut rng, 16384);
    let lut_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&lut_f64[..4096]));
    let lut_i8_v = common::upload_bytes(&b, Elem::U8, &lut_i8_raw);

    let mut banks: [Vec<View<MetalBackend>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut s_banks: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
    for _ in 0..n_banks {
        s_banks.push(common::upload_bytes(
            &b,
            Elem::F16,
            &encode_f16_le(&rand_scales_f64(&mut rng, n as usize)),
        ));
        for (bi, &b_bits) in [2usize, 3, 4].iter().enumerate() {
            let bytes = (n as usize) * (k as usize) * b_bits / 8;
            banks[bi].push(common::upload_bytes(&b, Elem::U8, &rand_bytes(&mut rng, bytes)));
        }
    }

    let w_cnt = f64::from(k) * f64::from(n);
    let bench_one = |label: &str, kind: i32, b_bits: i32, disjoint_out: bool| {
        let bi = (b_bits - 2) as usize;
        let bytes_read = w_cnt * (b_bits as f64 / 8.0) + f64::from(n) * 2.0;
        let pipe = b
            .pipeline(
                &def,
                &Instance {
                    templates: &[
                        ("K_DIM", TemplateValue::Int(k as i32)),
                        ("B_BITS", TemplateValue::Int(b_bits)),
                        ("KIND", TemplateValue::Int(kind)),
                    ],
                    inputs: &[
                        (Elem::F16, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::F16, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .expect("compile c0b bench");
        let us = time_batched_us(&b, n_banks, |batch, r| {
            let dst = if disjoint_out { &out_banks[r] } else { &out_v };
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe,
                    inputs: &[
                        Arg::Buf(&x_v),
                        Arg::Buf(&banks[bi][r]),
                        Arg::Buf(&s_banks[r]),
                        Arg::Buf(&lut_v),
                        Arg::Buf(&lut_i8_v),
                        Arg::scalar_i32(n as i32),
                    ],
                    outputs: &[dst],
                    grid: [n.div_ceil(16) * 128, 1, 1],
                    group: [128, 1, 1],
                },
            )
            .unwrap();
        });
        let gbs = bytes_read / us / 1e3;
        let gws = w_cnt / us / 1e3;
        let tag = if disjoint_out { "pipe" } else { "serl" };
        println!("  [K={b_bits} {tag}] {label:42}: {us:6.2} us | {gbs:6.1} GB/s | {gws:7.1} Gw/s");
    };

    println!("\n--- Reference (same loop, 32-bank 134-269 MiB cold DRAM, serial vs 0-barrier pipelined) ---");
    bench_one("Clean HR-NAX T4 (0-mul bit-magic, 4 bpw)", 11, 4, false);
    bench_one("Clean HR-NAX T4 (0-mul bit-magic, 4 bpw)", 11, 4, true);
    bench_one("Multiplicative CPTC (2-mul, 128B const)", 18, 2, false);
    bench_one("Multiplicative CPTC (2-mul, 128B const)", 18, 2, true);
    bench_one("Multiplicative CPTC (2-mul, 128B const)", 18, 4, false);
    bench_one("Multiplicative CPTC (2-mul, 128B const)", 18, 4, true);

    println!("\n--- Family 1: Direct-L1 V=2 (0.5 load/w, half2 vs char2) ---");
    for &disjoint in &[false, true] {
        bench_one("Direct-L1 V=2 L=10 (4 KiB h2, dev L1)", 4, 2, disjoint);
        bench_one("Direct-L1 V=2 L=11 (8 KiB h2, dev L1)", 6, 2, disjoint);
        bench_one("Direct-L1 V=2 L=12 (8 KiB c2, dev L1)", 17, 2, disjoint);
        bench_one("Direct-L1 V=2 L=10 (4 KiB h2, dev L1)", 4, 3, disjoint);
        bench_one("Direct-L1 V=2 L=11 (8 KiB h2, dev L1)", 6, 3, disjoint);
        bench_one("Direct-L1 V=2 L=12 (8 KiB c2, dev L1)", 17, 3, disjoint);
        bench_one("Direct-L1 V=2 L=11 (8 KiB h2, dev L1)", 6, 4, disjoint);
        bench_one("Direct-L1 V=2 L=12 (8 KiB c2, dev L1)", 17, 4, disjoint);
    }

    println!("\n--- Family 2: Direct-L1 V=4 Single-Stage (0.25 load/w, 2.0 bpw) ---");
    for &disjoint in &[false, true] {
        bench_one("Direct-L1 V=4 L=10 (8 KiB h4, dev L1)", 8, 2, disjoint);
        bench_one("Direct-L1 V=4 L=11 (8 KiB c4, dev L1)", 12, 2, disjoint);
        bench_one("Direct-L1 V=4 L=12 (16 KiB c4, dev L1)", 13, 2, disjoint);
    }

    println!("\n--- Family 3: 2-Stage Residual V=4 (0.5 load/w, shared x4, 0 per-w alpha mul!) ---");
    for &disjoint in &[false, true] {
        bench_one("2-Stage V=4 L=10 (8 KiB h4, 1.5+1.5)", 14, 3, disjoint);
        bench_one("2-Stage V=4 L=11 (8 KiB c4, 1.5+1.5)", 15, 3, disjoint);
        bench_one("2-Stage V=4 L=12 (16 KiB c4, 1.5+1.5)", 16, 3, disjoint);
        bench_one("2-Stage V=4 L=10 (8 KiB h4, 2.0+2.0)", 14, 4, disjoint);
        bench_one("2-Stage V=4 L=11 (8 KiB c4, 2.0+2.0)", 15, 4, disjoint);
        bench_one("2-Stage V=4 L=12 (16 KiB c4, 2.0+2.0)", 16, 4, disjoint);
    }

    println!("\n--- Family 4: SWAR Zero-Mul GF(2)-TwoDice (128 B const) ---");
    bench_one("SWAR GF(2)-TwoDice L=14 (128 B const)", 10, 2, true);
    bench_one("SWAR GF(2)-TwoDice L=14 (128 B const)", 10, 4, true);
}
