//! Gate C0 clean-room silicon microbenchmark & correctness/0-ULP suite for Native CPTC-NAX
//! (`C2` / `C3` / `C4` 1-sided per-row 1D bitshift trellis + 63-byte antisymmetric `int8_t` table).
//!
//! Zero real model weights are loaded — all tensors are synthetic PRNG draws.
//! Zero production files in `src/` are modified.
//!
//! Run correctness & 0-ULP parity tests:
//!   `cargo test -p hrnax-kernels --test bench_cptc_c0`
//! Run Gate C0 quiet-window M5 Max silicon microbench:
//!   `cargo test -p hrnax-kernels --release --test bench_cptc_c0 -- --ignored --nocapture`

mod common;

use std::time::Instant;

use gpu_rt::{
    Arg, Backend, Elem, Instance, KernelDef, Lang, Launch, MetalBackend, TemplateValue, View,
};
use hrnax_format::Tier;
use hrnax_kernels::{HrnaxDenseLinear, HrnaxT6DenseLinear, HwClass, Phase, RotatedInput};
use hrnax_ref::{SplitMix64, encode_f16_le, f16_round_f64, pack_t6_le, quantize_row_t6};

const WARMUP: usize = 5;
const ITERS: usize = 35;

const CPTC_C0: u16 = 0xC8B5;
const CPTC_C1: u16 = 0x35B5;

const CPTC_TBL_I8: [i8; 63] = [
    -127, -109, -99, -91, -85, -79, -75, -70, -66, -62, -59, -55, -52, -49, -46, -43, -40, -38,
    -35, -32, -30, -27, -24, -22, -19, -17, -14, -11, -9, -6, -3, 0, 3, 6, 9, 11, 14, 17, 19, 22,
    24, 27, 30, 32, 35, 38, 40, 43, 46, 49, 52, 55, 59, 62, 66, 70, 75, 79, 85, 91, 99, 109, 127,
];

const MPP_HEADER: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";
const CPTC_HELPERS_MSL: &str = include_str!("cptc_c0/cptc_helpers.metal");
const CPTC_DECODE_BODY_MSL: &str = include_str!("cptc_c0/cptc_decode_row.metal");
const CPTC_PREFILL_TG_BODY_MSL: &str = include_str!("cptc_c0/cptc_prefill_tg_nax.metal");
const CPTC_DEQUANT_I8_BODY_MSL: &str = include_str!("cptc_c0/cptc_dequant_i8.metal");
const DIRECT_8B_PREFILL_BODY_MSL: &str = include_str!("cptc_c0/direct_8b_prefill_nax.metal");
const TRACK_A_HELPERS_MSL: &str = include_str!("cptc_c0/track_a_helpers.metal");
const TRACK_A_DECODE_BODY_MSL: &str = include_str!("cptc_c0/track_a_decode_row.metal");
const CPTC_FAST_HELPERS_MSL: &str = include_str!("cptc_c0/cptc_fast_probe.metal");
const CPTC_FAST_BODY_MSL: &str = include_str!("cptc_c0/cptc_fast_probe_body.metal");

fn cptc_state_idx(q: u16) -> usize {
    let u = (q.wrapping_mul(CPTC_C0) >> 11) as usize;
    let v = (q.wrapping_mul(CPTC_C1) >> 11) as usize;
    u + v
}

fn cptc_decode_block_i8(bytes: &[u8], w_blk: usize, b_bits: usize, out: &mut [i8]) {
    let n_bits = w_blk * b_bits;
    assert_eq!(bytes.len() * 8, n_bits);
    assert_eq!(out.len(), w_blk);
    for (j, dst) in out.iter_mut().enumerate() {
        let start = ((j + 1) * b_bits + n_bits - 16) % n_bits;
        let mut q = 0u16;
        for m in 0..16 {
            let bit_pos = (start + m) % n_bits;
            let bit = (bytes[bit_pos >> 3] >> (bit_pos & 7)) & 1;
            q |= u16::from(bit) << m;
        }
        *dst = CPTC_TBL_I8[cptc_state_idx(q)];
    }
}

fn cptc_decode_matrix_i8(raw: &[u8], n: usize, k: usize, b_bits: usize) -> Vec<i8> {
    assert_eq!(k % 128, 0);
    let row_bytes = k * b_bits / 8;
    assert_eq!(raw.len(), n * row_bytes);
    let full_blocks = k / 256;
    let has_tail = (k % 256) == 128;
    let blk256_bytes = 32 * b_bits;
    let mut q_all = vec![0i8; n * k];
    for r in 0..n {
        let r_raw = &raw[r * row_bytes..(r + 1) * row_bytes];
        let r_out = &mut q_all[r * k..(r + 1) * k];
        for blk in 0..full_blocks {
            cptc_decode_block_i8(
                &r_raw[blk * blk256_bytes..(blk + 1) * blk256_bytes],
                256,
                b_bits,
                &mut r_out[blk * 256..(blk + 1) * 256],
            );
        }
        if has_tail {
            let off = full_blocks * blk256_bytes;
            cptc_decode_block_i8(
                &r_raw[off..off + 16 * b_bits],
                128,
                b_bits,
                &mut r_out[full_blocks * 256..],
            );
        }
    }
    q_all
}

fn matmul_i8_per_row_f64(
    x_f64: &[f64],
    q_i8: &[i8],
    s_f64: &[f64],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for mi in 0..m {
        let xr = &x_f64[mi * k..(mi + 1) * k];
        for ni in 0..n {
            let qr = &q_i8[ni * k..(ni + 1) * k];
            let mut sum = 0.0f64;
            for ki in 0..k {
                sum += xr[ki] * f64::from(qr[ki]);
            }
            out[mi * n + ni] = s_f64[ni] * sum;
        }
    }
    out
}

/// OCP FP8 E4M3FN byte -> f64 (no infinities; 0x7F and 0xFF are NaN).
fn e4m3fn_to_f64(byte: u8) -> f64 {
    let sign = if (byte & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (byte >> 3) & 0x0F;
    let man = byte & 0x07;
    assert!(
        !(exp == 15 && man == 7),
        "unexpected E4M3 NaN byte 0x{byte:02X}"
    );
    let mag = if exp == 0 {
        f64::from(man) * (2.0f64).powi(-9)
    } else {
        (1.0 + f64::from(man) / 8.0) * (2.0f64).powi(i32::from(exp) - 7)
    };
    sign * mag
}

fn def_cptc_decode() -> KernelDef {
    KernelDef {
        name: "cptc_c0_decode_row",
        lang: Lang::Msl,
        header: CPTC_HELPERS_MSL.into(),
        body: CPTC_DECODE_BODY_MSL.into(),
        inputs: vec!["x", "w", "s", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

fn def_cptc_prefill_tg() -> KernelDef {
    KernelDef {
        name: "cptc_c0_prefill_tg_nax",
        lang: Lang::Msl,
        header: format!("{MPP_HEADER}\n{CPTC_HELPERS_MSL}"),
        body: CPTC_PREFILL_TG_BODY_MSL.into(),
        inputs: vec!["x", "w", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn def_cptc_dequant_i8() -> KernelDef {
    KernelDef {
        name: "cptc_c0_dequant_i8",
        lang: Lang::Msl,
        header: CPTC_HELPERS_MSL.into(),
        body: CPTC_DEQUANT_I8_BODY_MSL.into(),
        inputs: vec!["w", "n_dim", "k_dim"],
        outputs: vec!["out_i8"],
    }
}

fn def_direct_8b_prefill() -> KernelDef {
    KernelDef {
        name: "cptc_c0_direct_8b_prefill_nax",
        lang: Lang::Msl,
        header: MPP_HEADER.into(),
        body: DIRECT_8B_PREFILL_BODY_MSL.into(),
        inputs: vec!["x", "w", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn def_track_a_probe() -> KernelDef {
    KernelDef {
        name: "cptc_c0_track_a_probe",
        lang: Lang::Msl,
        header: TRACK_A_HELPERS_MSL.into(),
        body: TRACK_A_DECODE_BODY_MSL.into(),
        inputs: vec!["x", "w", "s", "n_dim"],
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
        .map(|_| {
            let v = 0.0004 + 0.0020 * ((rng.next_u64() >> 40) as f64 / (1u64 << 24) as f64);
            f16_round_f64(v)
        })
        .collect()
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

fn time_batched_us<F>(b: &MetalBackend, reps: usize, mut encode_rep: F) -> (f64, f64)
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
    let mut wall = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t0 = Instant::now();
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        let stats = b.wait(b.commit(batch)).unwrap();
        wall.push(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        gpu.push(stats.gpu_seconds * 1e6 / reps as f64);
    }
    (median_us(gpu), median_us(wall))
}

fn rows_bucket(m: u32) -> i32 {
    if m <= 1 {
        1
    } else if m <= 2 {
        2
    } else if m <= 4 {
        4
    } else if m <= 8 {
        8
    } else {
        16
    }
}

#[test]
fn cptc_c0_constants_equidistribution_and_table_symmetry() {
    assert_eq!(CPTC_TBL_I8[31], 0);
    for i in 0..31 {
        assert_eq!(
            CPTC_TBL_I8[i],
            -CPTC_TBL_I8[62 - i],
            "table antisymmetry broken at {i}"
        );
    }
    let mut bins = [0u32; 1024];
    let mut idx_counts = [0u32; 63];
    for q in 0u32..65536 {
        let q16 = q as u16;
        let u = (q16.wrapping_mul(CPTC_C0) >> 11) as usize;
        let v = (q16.wrapping_mul(CPTC_C1) >> 11) as usize;
        bins[(u << 5) | v] += 1;
        idx_counts[u + v] += 1;
    }
    for (b, &cnt) in bins.iter().enumerate() {
        assert_eq!(cnt, 64, "bin {b} count={cnt} != 64");
    }
    for (i, &cnt) in idx_counts.iter().enumerate() {
        let want = (32 - (i as i32 - 31).unsigned_abs()) * 64;
        assert_eq!(cnt, want, "triangular idx {i} count={cnt} != {want}");
    }
}

#[test]
fn cptc_c0_decode_parity_and_zero_ulp() {
    let b = common::backend();
    let def = def_cptc_decode();
    let mut rng = SplitMix64::new(0xC0DE_0001);

    for &b_bits in &[2i32, 3, 4] {
        // Cover both K % 256 == 0 (512, 2048) and K % 256 == 128 tail (1152, 2304).
        for &(k, n) in &[(512u32, 96u32), (1152, 80), (2048, 64), (2304, 48)] {
            let (ku, nu, bu) = (k as usize, n as usize, b_bits as usize);
            let raw = rand_bytes(&mut rng, nu * ku * bu / 8);
            let s_f64 = rand_scales_f64(&mut rng, nu);
            let q_i8 = cptc_decode_matrix_i8(&raw, nu, ku, bu);

            let w_v = common::upload_bytes(&b, Elem::U8, &raw);
            let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_f64));

            let x16_f32 = common::rand_normal_f32(&mut rng, 16 * ku, 0.7);
            let x16_f64 = common::round_elem_f64(Elem::F16, &x16_f32);
            let x16_v = common::upload_f32(&b, Elem::F16, &x16_f32);
            let want16 = matmul_i8_per_row_f64(&x16_f64, &q_i8, &s_f64, 16, nu, ku);

            // Reference M=1 outputs per row (using LUT_MODE=0) to verify 0-ULP invariance across M and LUT modes.
            let mut m1_bits_per_row: Vec<Vec<u32>> = Vec::with_capacity(16);
            let pipe_m1_lut0 = b
                .pipeline(
                    &def,
                    &Instance {
                        templates: &[
                            ("K_DIM", TemplateValue::Int(k as i32)),
                            ("B_BITS", TemplateValue::Int(b_bits)),
                            ("ROWS", TemplateValue::Int(1)),
                            ("LUT_MODE", TemplateValue::Int(0)),
                            ("OutT", TemplateValue::Type(Elem::F32)),
                        ],
                        inputs: &[
                            (Elem::F16, false),
                            (Elem::U8, false),
                            (Elem::F16, false),
                            (Elem::I32, true),
                            (Elem::I32, true),
                        ],
                        outputs: &[Elem::F32],
                    },
                )
                .expect("compile cptc m1 lut0");

            for row in 0..16usize {
                let xr_v = x16_v.slice((row * ku) as u64, ku as u64);
                let out_v = common::alloc_out(&b, Elem::F32, nu);
                let mut batch = b.begin();
                b.dispatch(
                    &mut batch,
                    &Launch {
                        pipeline: &pipe_m1_lut0,
                        inputs: &[
                            Arg::Buf(&xr_v),
                            Arg::Buf(&w_v),
                            Arg::Buf(&s_v),
                            Arg::scalar_i32(1),
                            Arg::scalar_i32(n as i32),
                        ],
                        outputs: &[&out_v],
                        grid: [n.div_ceil(16) * 128, 1, 1],
                        group: [128, 1, 1],
                    },
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let got = common::read_f32(&b, &out_v);
                let rel = common::rel_rms(&got, &want16[row * nu..(row + 1) * nu]);
                assert!(
                    rel <= 1e-5,
                    "C{b_bits} K={k} N={n} M=1 row={row} rel_rms={rel:.3e} > 1e-5"
                );
                m1_bits_per_row.push(got.iter().map(|v| v.to_bits()).collect());
            }

            // Check ALL 4 LUT modes at M = 1, 7, 8, 16 for exact 0-ULP identity vs M=1 LUT=0!
            for lut_mode in 0..4i32 {
                for &m in &[1u32, 7, 8, 16] {
                    let rb = rows_bucket(m);
                    let pipe = b
                        .pipeline(
                            &def,
                            &Instance {
                                templates: &[
                                    ("K_DIM", TemplateValue::Int(k as i32)),
                                    ("B_BITS", TemplateValue::Int(b_bits)),
                                    ("ROWS", TemplateValue::Int(rb)),
                                    ("LUT_MODE", TemplateValue::Int(lut_mode)),
                                    ("OutT", TemplateValue::Type(Elem::F32)),
                                ],
                                inputs: &[
                                    (Elem::F16, false),
                                    (Elem::U8, false),
                                    (Elem::F16, false),
                                    (Elem::I32, true),
                                    (Elem::I32, true),
                                ],
                                outputs: &[Elem::F32],
                            },
                        )
                        .expect("compile cptc decode");
                    let xm_v = x16_v.slice(0, (m as usize * ku) as u64);
                    let out_v = common::alloc_out(&b, Elem::F32, m as usize * nu);
                    let mut batch = b.begin();
                    b.dispatch(
                        &mut batch,
                        &Launch {
                            pipeline: &pipe,
                            inputs: &[
                                Arg::Buf(&xm_v),
                                Arg::Buf(&w_v),
                                Arg::Buf(&s_v),
                                Arg::scalar_i32(m as i32),
                                Arg::scalar_i32(n as i32),
                            ],
                            outputs: &[&out_v],
                            grid: [n.div_ceil(16) * 128, m.div_ceil(rb as u32), 1],
                            group: [128, 1, 1],
                        },
                    )
                    .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    let got = common::read_f32(&b, &out_v);
                    for row in 0..m as usize {
                        let row_bits: Vec<u32> = got[row * nu..(row + 1) * nu]
                            .iter()
                            .map(|v| v.to_bits())
                            .collect();
                        assert_eq!(
                            row_bits, m1_bits_per_row[row],
                            "0-ULP mismatch: C{b_bits} K={k} N={n} LUT={lut_mode} M={m} row={row}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cptc_c0_prefill_nax_parity() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    if k_nax.hw_class() != HwClass::Nax {
        eprintln!("skipping NAX prefill parity on non-NAX GPU");
        return;
    }

    let def_tg = def_cptc_prefill_tg();
    let def_deq = def_cptc_dequant_i8();
    let def_dir = def_direct_8b_prefill();
    let mut rng = SplitMix64::new(0xC0AF_0002);

    for &b_bits in &[2i32, 3, 4] {
        for &(m, k, n) in &[(128u32, 2048u32, 256u32), (128, 2304, 192)] {
            let (mu, ku, nu, bu) = (m as usize, k as usize, n as usize, b_bits as usize);
            let raw = rand_bytes(&mut rng, nu * ku * bu / 8);
            let s_f64 = rand_scales_f64(&mut rng, nu);
            let q_i8 = cptc_decode_matrix_i8(&raw, nu, ku, bu);

            let x_f32 = common::rand_normal_f32(&mut rng, mu * ku, 0.7);
            let x_f64 = common::round_elem_f64(Elem::F16, &x_f32);
            let want = matmul_i8_per_row_f64(&x_f64, &q_i8, &s_f64, mu, nu, ku);

            let x_v = common::upload_f32(&b, Elem::F16, &x_f32);
            let w_v = common::upload_bytes(&b, Elem::U8, &raw);
            let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_f64));

            // 1. Double-buffered TG int8_t NAX (both TN=64 and TN=32)
            for &tn in &[64i32, 32] {
                let pipe = b
                    .pipeline(
                        &def_tg,
                        &Instance {
                            templates: &[
                                ("TM", TemplateValue::Int(64)),
                                ("TN", TemplateValue::Int(tn)),
                                ("TK", TemplateValue::Int(64)),
                                ("NSG", TemplateValue::Int(4)),
                                ("B_BITS", TemplateValue::Int(b_bits)),
                            ],
                            inputs: &[
                                (Elem::F16, false),
                                (Elem::U8, false),
                                (Elem::F16, false),
                                (Elem::I32, true),
                                (Elem::I32, true),
                                (Elem::I32, true),
                            ],
                            outputs: &[Elem::F32],
                        },
                    )
                    .expect("compile cptc tg nax");
                let out_v = common::alloc_out(&b, Elem::F32, mu * nu);
                let mut batch = b.begin();
                b.dispatch(
                    &mut batch,
                    &Launch {
                        pipeline: &pipe,
                        inputs: &[
                            Arg::Buf(&x_v),
                            Arg::Buf(&w_v),
                            Arg::Buf(&s_v),
                            Arg::scalar_i32(m as i32),
                            Arg::scalar_i32(n as i32),
                            Arg::scalar_i32(k as i32),
                        ],
                        outputs: &[&out_v],
                        grid: [n.div_ceil(tn as u32) * 128, m.div_ceil(64), 1],
                        group: [128, 1, 1],
                    },
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let got = common::read_f32(&b, &out_v);
                let rel = common::rel_rms(&got, &want);
                assert!(
                    rel <= 1e-5,
                    "C{b_bits} TG-NAX TN={tn} K={k} N={n} rel_rms={rel:.3e} > 1e-5"
                );
            }

            // 2. Decode-once to device int8_t + direct int8_t NAX
            let pipe_deq = b
                .pipeline(
                    &def_deq,
                    &Instance {
                        templates: &[("B_BITS", TemplateValue::Int(b_bits))],
                        inputs: &[(Elem::U8, false), (Elem::I32, true), (Elem::I32, true)],
                        outputs: &[Elem::U8],
                    },
                )
                .expect("compile cptc dequant i8");
            let pipe_dir = b
                .pipeline(
                    &def_dir,
                    &Instance {
                        templates: &[
                            ("TM", TemplateValue::Int(64)),
                            ("TN", TemplateValue::Int(64)),
                            ("NSG", TemplateValue::Int(4)),
                            ("IS_FP8", TemplateValue::Int(0)),
                        ],
                        inputs: &[
                            (Elem::F16, false),
                            (Elem::U8, false),
                            (Elem::F16, false),
                            (Elem::I32, true),
                            (Elem::I32, true),
                            (Elem::I32, true),
                        ],
                        outputs: &[Elem::F32],
                    },
                )
                .expect("compile direct i8 nax");

            let scratch_i8 = common::alloc_out(&b, Elem::U8, nu * ku);
            let out_v = common::alloc_out(&b, Elem::F32, mu * nu);
            let n_segs = k / 16;
            let mut batch = b.begin();
            b.dispatch(
                &mut batch,
                &Launch {
                    pipeline: &pipe_deq,
                    inputs: &[
                        Arg::Buf(&w_v),
                        Arg::scalar_i32(n as i32),
                        Arg::scalar_i32(k as i32),
                    ],
                    outputs: &[&scratch_i8],
                    grid: [n_segs, n, 1],
                    group: [n_segs.min(128), 1, 1],
                },
            )
            .unwrap();
            b.dispatch(
                &mut batch,
                &Launch {
                    pipeline: &pipe_dir,
                    inputs: &[
                        Arg::Buf(&x_v),
                        Arg::Buf(&scratch_i8),
                        Arg::Buf(&s_v),
                        Arg::scalar_i32(m as i32),
                        Arg::scalar_i32(n as i32),
                        Arg::scalar_i32(k as i32),
                    ],
                    outputs: &[&out_v],
                    grid: [n.div_ceil(64) * 128, m.div_ceil(64), 1],
                    group: [128, 1, 1],
                },
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();

            // Verify unpacked int8_t bytes bit-for-bit first!
            let unpacked_raw = common::read_raw(&b, &scratch_i8);
            let want_raw: Vec<u8> = q_i8.iter().map(|&v| v as u8).collect();
            assert_eq!(
                unpacked_raw, want_raw,
                "C{b_bits} K={k} dequant_i8 byte mismatch"
            );

            let got = common::read_f32(&b, &out_v);
            let rel = common::rel_rms(&got, &want);
            assert!(
                rel <= 1e-5,
                "C{b_bits} Decode-Once NAX K={k} N={n} rel_rms={rel:.3e} > 1e-5"
            );
        }
    }
}

#[test]
fn cptc_c0_fp8_e4m3_nax_parity() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    if k_nax.hw_class() != HwClass::Nax {
        eprintln!("skipping FP8 E4M3 NAX parity on non-NAX GPU");
        return;
    }

    let def_dir = def_direct_8b_prefill();
    let pipe = b
        .pipeline(
            &def_dir,
            &Instance {
                templates: &[
                    ("TM", TemplateValue::Int(64)),
                    ("TN", TemplateValue::Int(64)),
                    ("NSG", TemplateValue::Int(4)),
                    ("IS_FP8", TemplateValue::Int(1)),
                ],
                inputs: &[
                    (Elem::F16, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                outputs: &[Elem::F32],
            },
        )
        .expect("compile direct fp8_e4m3 nax");

    let (m, k, n) = (128usize, 512usize, 128usize);
    let mut rng = SplitMix64::new(0xC0F8_0003);
    // Avoid E4M3 NaN bytes (0x7F, 0xFF) and keep moderate exponents (exp in 0..=11) for clean range.
    let fp8_bytes: Vec<u8> = (0..n * k)
        .map(|_| {
            let r = rng.next_u64();
            let sign = ((r >> 63) as u8) << 7;
            let exp = ((r >> 48) % 12) as u8;
            let man = ((r >> 40) & 7) as u8;
            sign | (exp << 3) | man
        })
        .collect();
    let s_f64 = rand_scales_f64(&mut rng, n);
    let x_f32 = common::rand_normal_f32(&mut rng, m * k, 0.5);
    let x_f64 = common::round_elem_f64(Elem::F16, &x_f32);

    let mut want = vec![0.0f64; m * n];
    let w_f64: Vec<f64> = fp8_bytes.iter().map(|&byte| e4m3fn_to_f64(byte)).collect();
    for mi in 0..m {
        for ni in 0..n {
            let mut sum = 0.0f64;
            for ki in 0..k {
                sum += x_f64[mi * k + ki] * w_f64[ni * k + ki];
            }
            want[mi * n + ni] = s_f64[ni] * sum;
        }
    }

    let x_v = common::upload_f32(&b, Elem::F16, &x_f32);
    let w_v = common::upload_bytes(&b, Elem::U8, &fp8_bytes);
    let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_f64));
    let out_v = common::alloc_out(&b, Elem::F32, m * n);

    let mut batch = b.begin();
    b.dispatch(
        &mut batch,
        &Launch {
            pipeline: &pipe,
            inputs: &[
                Arg::Buf(&x_v),
                Arg::Buf(&w_v),
                Arg::Buf(&s_v),
                Arg::scalar_i32(m as i32),
                Arg::scalar_i32(n as i32),
                Arg::scalar_i32(k as i32),
            ],
            outputs: &[&out_v],
            grid: [(n as u32).div_ceil(64) * 128, (m as u32).div_ceil(64), 1],
            group: [128, 1, 1],
        },
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();

    let got = common::read_f32(&b, &out_v);
    let rel = common::rel_rms(&got, &want);
    assert!(rel <= 1e-5, "FP8 E4M3 NAX rel_rms={rel:.3e} > 1e-5");
}

fn make_t6_fixture(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    k: u32,
    n: u32,
) -> HrnaxT6DenseLinear<MetalBackend> {
    let (ku, nu) = (k as usize, n as usize);
    let w_f64: Vec<f64> = (0..nu * ku).map(|_| rng.normal_f64() * 0.08).collect();
    let (q_hi, q_lo, s_f32) = quantize_row_t6(&w_f64, nu, ku);
    let (w_hi, w_lo) = pack_t6_le(&q_hi, &q_lo);
    let s_f64: Vec<f64> = s_f32.iter().map(|&v| f64::from(v)).collect();
    let su_f64 = common::rand_su_f64(rng, ku);
    HrnaxT6DenseLinear {
        w_hi: common::upload_bytes(b, Elem::U8, &w_hi),
        w_lo: common::upload_bytes(b, Elem::U8, &w_lo),
        s: common::upload_bytes(b, Elem::F16, &encode_f16_le(&s_f64)),
        su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&su_f64)),
        in_features: k,
        out_features: n,
    }
}

#[test]
#[ignore = "Gate C0 quiet-window M5 Max silicon microbench"]
fn cptc_c0_silicon_microbench() {
    let b = common::backend();
    let hk = common::kernels(&b, None);
    let caps = b.caps();
    println!("=== Gate C0 — Native CPTC-NAX Silicon Microbench ===");
    println!(
        "Device: {} (arch={}, hw_class={:?}, os={}.{}.{}, WARMUP={}, ITERS={})",
        caps.device_name,
        caps.arch_name,
        hk.hw_class(),
        caps.os_version.0,
        caps.os_version.1,
        caps.os_version.2,
        WARMUP,
        ITERS
    );

    let mut rng = SplitMix64::new(0xC0BE_4C40);
    let def_dec = def_cptc_decode();
    let def_tg = def_cptc_prefill_tg();
    let def_deq = def_cptc_dequant_i8();
    let def_dir = def_direct_8b_prefill();
    let def_ta = def_track_a_probe();

    // -------------------------------------------------------------------------
    // 1. Cold-DRAM Decode (2048 -> 8192, 16 disjoint banks = 128-256 MiB working set)
    // -------------------------------------------------------------------------
    let (k_dec, n_dec) = (2048u32, 8192u32);
    let n_banks = 16usize;
    let x8_v = common::upload_f32(
        &b,
        Elem::F16,
        &common::rand_normal_f32(&mut rng, 8 * k_dec as usize, 0.5),
    );
    let c8_v = common::upload_f32(&b, Elem::F32, &[0.0f32; 8]);
    let out8_v = common::alloc_out(&b, Elem::F32, 8 * n_dec as usize);

    // Same-run T4 / T8 baselines (cold-DRAM 16 banks)
    let mut t4_banks: Vec<HrnaxDenseLinear<MetalBackend>> = Vec::with_capacity(n_banks);
    let mut t8_banks: Vec<HrnaxDenseLinear<MetalBackend>> = Vec::with_capacity(n_banks);
    for _ in 0..n_banks {
        t4_banks.push(common::quant_dense_fixture(&b, &mut rng, Tier::T4, k_dec, n_dec).0);
        t8_banks.push(common::quant_dense_fixture(&b, &mut rng, Tier::T8, k_dec, n_dec).0);
    }

    println!("\n--- 1. Cold-DRAM Decode (K={k_dec} -> N={n_dec}, {n_banks} disjoint banks) ---");
    for &m in &[1u32, 8] {
        let xm = x8_v.slice(0, m as u64 * k_dec as u64);
        let cm = c8_v.slice(0, m as u64);
        let om = out8_v.slice(0, m as u64 * n_dec as u64);
        let rot = RotatedInput { x_rot: &xm, c: &cm };

        let (t4_us, _) = time_batched_us(&b, n_banks, |batch, r| {
            hk.project_prerotated(batch, &t4_banks[r], rot, m, Phase::Decode, &om)
                .unwrap();
        });
        let (t8_us, _) = time_batched_us(&b, n_banks, |batch, r| {
            hk.project_prerotated(batch, &t8_banks[r], rot, m, Phase::Decode, &om)
                .unwrap();
        });
        let w_cnt = f64::from(k_dec) * f64::from(n_dec);
        let t4_bytes = w_cnt * 0.5 + f64::from(n_dec) * 2.0;
        let t8_bytes = w_cnt * 1.0 + f64::from(n_dec) * 2.0;
        println!(
            "  [M={m}] Baseline T4 (4.01 bpw): {t4_us:6.2} us | {:6.1} GB/s | {:7.1} Gw/s (eff {:7.1})",
            t4_bytes / t4_us / 1e3,
            w_cnt / t4_us / 1e3,
            f64::from(m) * w_cnt / t4_us / 1e3,
        );
        println!(
            "  [M={m}] Baseline T8 (8.01 bpw): {t8_us:6.2} us | {:6.1} GB/s | {:7.1} Gw/s (eff {:7.1})",
            t8_bytes / t8_us / 1e3,
            w_cnt / t8_us / 1e3,
            f64::from(m) * w_cnt / t8_us / 1e3,
        );
    }

    // Track best M=1 result per B_BITS for scorecard
    let mut best_m1 = [(0.0f64, 0.0f64, ""); 3]; // (gb_s, gw_s, lut_name)
    let lut_names = ["const_i8", "tg_i8   ", "simd_reg", "const_f16"];

    for (bi, &b_bits) in [2i32, 3, 4].iter().enumerate() {
        let row_bytes = (k_dec as usize) * (b_bits as usize) / 8;
        let bank_bytes = (n_dec as usize) * row_bytes;
        let mut w_banks: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
        let mut s_banks: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
        for _ in 0..n_banks {
            w_banks.push(common::upload_bytes(
                &b,
                Elem::U8,
                &rand_bytes(&mut rng, bank_bytes),
            ));
            s_banks.push(common::upload_bytes(
                &b,
                Elem::F16,
                &encode_f16_le(&rand_scales_f64(&mut rng, n_dec as usize)),
            ));
        }

        let w_cnt = f64::from(k_dec) * f64::from(n_dec);
        let bytes_read = bank_bytes as f64 + f64::from(n_dec) * 2.0;

        for lut_mode in 0..4i32 {
            for &m in &[1u32, 8] {
                let rb = rows_bucket(m);
                let pipe = b
                    .pipeline(
                        &def_dec,
                        &Instance {
                            templates: &[
                                ("K_DIM", TemplateValue::Int(k_dec as i32)),
                                ("B_BITS", TemplateValue::Int(b_bits)),
                                ("ROWS", TemplateValue::Int(rb)),
                                ("LUT_MODE", TemplateValue::Int(lut_mode)),
                                ("OutT", TemplateValue::Type(Elem::F32)),
                            ],
                            inputs: &[
                                (Elem::F16, false),
                                (Elem::U8, false),
                                (Elem::F16, false),
                                (Elem::I32, true),
                                (Elem::I32, true),
                            ],
                            outputs: &[Elem::F32],
                        },
                    )
                    .unwrap();
                let xm = x8_v.slice(0, m as u64 * k_dec as u64);
                let om = out8_v.slice(0, m as u64 * n_dec as u64);
                let (us, _) = time_batched_us(&b, n_banks, |batch, r| {
                    b.dispatch(
                        batch,
                        &Launch {
                            pipeline: &pipe,
                            inputs: &[
                                Arg::Buf(&xm),
                                Arg::Buf(&w_banks[r]),
                                Arg::Buf(&s_banks[r]),
                                Arg::scalar_i32(m as i32),
                                Arg::scalar_i32(n_dec as i32),
                            ],
                            outputs: &[&om],
                            grid: [n_dec.div_ceil(16) * 128, m.div_ceil(rb as u32), 1],
                            group: [128, 1, 1],
                        },
                    )
                    .unwrap();
                });
                let gbs = bytes_read / us / 1e3;
                let gws = w_cnt / us / 1e3;
                if m == 1 && gbs > best_m1[bi].0 {
                    best_m1[bi] = (gbs, gws, lut_names[lut_mode as usize]);
                }
                println!(
                    "  [M={m}] C{b_bits} ({}) : {us:6.2} us | {gbs:6.1} GB/s | {gws:7.1} Gw/s (eff {:7.1})",
                    lut_names[lut_mode as usize],
                    f64::from(m) * gws,
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Metal 4 NAX Prefill (M = 2048, K = 2048 -> N = 8192)
    // -------------------------------------------------------------------------
    let (m_pf, k_pf, n_pf) = (2048u32, 2048u32, 8192u32);
    let flops = 2.0 * f64::from(m_pf) * f64::from(k_pf) * f64::from(n_pf);
    let x_pf = common::upload_f32(
        &b,
        Elem::F16,
        &common::rand_normal_f32(&mut rng, m_pf as usize * k_pf as usize, 0.5),
    );
    let c_pf = common::upload_f32(&b, Elem::F32, &vec![0.0f32; m_pf as usize]);
    let out_pf = common::alloc_out(&b, Elem::F32, m_pf as usize * n_pf as usize);
    let rot_pf = RotatedInput {
        x_rot: &x_pf,
        c: &c_pf,
    };

    let t6_pf = make_t6_fixture(&b, &mut rng, k_pf, n_pf);
    let (t4_pf_us, _) = time_batched_us(&b, 1, |batch, _| {
        hk.project_prerotated(batch, &t4_banks[0], rot_pf, m_pf, Phase::Prefill, &out_pf)
            .unwrap();
    });
    let (t8_pf_us, _) = time_batched_us(&b, 1, |batch, _| {
        hk.project_prerotated(batch, &t8_banks[0], rot_pf, m_pf, Phase::Prefill, &out_pf)
            .unwrap();
    });
    let (t6_pf_us, _) = time_batched_us(&b, 1, |batch, _| {
        hk.project_t6_prerotated(batch, &t6_pf, rot_pf, m_pf, Phase::Prefill, &out_pf)
            .unwrap();
    });

    println!(
        "\n--- 2. Metal 4 NAX Prefill (M={m_pf}, K={k_pf} -> N={n_pf}, {:.2} GFLOPs) ---",
        flops / 1e9
    );
    println!(
        "  Baseline T4 direct int4b : {t4_pf_us:7.1} us | {:5.2} TF",
        flops / t4_pf_us / 1e6
    );
    println!(
        "  Baseline T8 direct int8  : {t8_pf_us:7.1} us | {:5.2} TF",
        flops / t8_pf_us / 1e6
    );
    println!(
        "  Baseline T6 TG-int8      : {t6_pf_us:7.1} us | {:5.2} TF",
        flops / t6_pf_us / 1e6
    );

    let s_pf = common::upload_bytes(
        &b,
        Elem::F16,
        &encode_f16_le(&rand_scales_f64(&mut rng, n_pf as usize)),
    );
    let scratch_i8 = common::alloc_out(&b, Elem::U8, n_pf as usize * k_pf as usize);
    let pipe_dir_i8 = b
        .pipeline(
            &def_dir,
            &Instance {
                templates: &[
                    ("TM", TemplateValue::Int(64)),
                    ("TN", TemplateValue::Int(64)),
                    ("NSG", TemplateValue::Int(4)),
                    ("IS_FP8", TemplateValue::Int(0)),
                ],
                inputs: &[
                    (Elem::F16, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();

    let mut best_tg_tf = [0.0f64; 3];
    let mut best_deq_tf = [0.0f64; 3];

    for (bi, &b_bits) in [2i32, 3, 4].iter().enumerate() {
        let w_pf = common::upload_bytes(
            &b,
            Elem::U8,
            &rand_bytes(
                &mut rng,
                n_pf as usize * k_pf as usize * b_bits as usize / 8,
            ),
        );
        for &tn in &[64i32, 32] {
            let pipe_tg = b
                .pipeline(
                    &def_tg,
                    &Instance {
                        templates: &[
                            ("TM", TemplateValue::Int(64)),
                            ("TN", TemplateValue::Int(tn)),
                            ("TK", TemplateValue::Int(64)),
                            ("NSG", TemplateValue::Int(4)),
                            ("B_BITS", TemplateValue::Int(b_bits)),
                        ],
                        inputs: &[
                            (Elem::F16, false),
                            (Elem::U8, false),
                            (Elem::F16, false),
                            (Elem::I32, true),
                            (Elem::I32, true),
                            (Elem::I32, true),
                        ],
                        outputs: &[Elem::F32],
                    },
                )
                .unwrap();
            let (us, _) = time_batched_us(&b, 1, |batch, _| {
                b.dispatch(
                    batch,
                    &Launch {
                        pipeline: &pipe_tg,
                        inputs: &[
                            Arg::Buf(&x_pf),
                            Arg::Buf(&w_pf),
                            Arg::Buf(&s_pf),
                            Arg::scalar_i32(m_pf as i32),
                            Arg::scalar_i32(n_pf as i32),
                            Arg::scalar_i32(k_pf as i32),
                        ],
                        outputs: &[&out_pf],
                        grid: [n_pf.div_ceil(tn as u32) * 128, m_pf.div_ceil(64), 1],
                        group: [128, 1, 1],
                    },
                )
                .unwrap();
            });
            let tf = flops / us / 1e6;
            if tf > best_tg_tf[bi] {
                best_tg_tf[bi] = tf;
            }
            println!("  C{b_bits} TG-NAX (64x{tn}x64)   : {us:7.1} us | {tf:5.2} TF");
        }

        // Decode-once -> device int8_t + direct int8_t NAX
        let pipe_deq = b
            .pipeline(
                &def_deq,
                &Instance {
                    templates: &[("B_BITS", TemplateValue::Int(b_bits))],
                    inputs: &[(Elem::U8, false), (Elem::I32, true), (Elem::I32, true)],
                    outputs: &[Elem::U8],
                },
            )
            .unwrap();
        let n_segs = k_pf / 16;
        let (deq_only_us, _) = time_batched_us(&b, 1, |batch, _| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_deq,
                    inputs: &[
                        Arg::Buf(&w_pf),
                        Arg::scalar_i32(n_pf as i32),
                        Arg::scalar_i32(k_pf as i32),
                    ],
                    outputs: &[&scratch_i8],
                    grid: [n_segs, n_pf, 1],
                    group: [n_segs.min(128), 1, 1],
                },
            )
            .unwrap();
        });
        let (deq_tot_us, _) = time_batched_us(&b, 1, |batch, _| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_deq,
                    inputs: &[
                        Arg::Buf(&w_pf),
                        Arg::scalar_i32(n_pf as i32),
                        Arg::scalar_i32(k_pf as i32),
                    ],
                    outputs: &[&scratch_i8],
                    grid: [n_segs, n_pf, 1],
                    group: [n_segs.min(128), 1, 1],
                },
            )
            .unwrap();
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_dir_i8,
                    inputs: &[
                        Arg::Buf(&x_pf),
                        Arg::Buf(&scratch_i8),
                        Arg::Buf(&s_pf),
                        Arg::scalar_i32(m_pf as i32),
                        Arg::scalar_i32(n_pf as i32),
                        Arg::scalar_i32(k_pf as i32),
                    ],
                    outputs: &[&out_pf],
                    grid: [n_pf.div_ceil(64) * 128, m_pf.div_ceil(64), 1],
                    group: [128, 1, 1],
                },
            )
            .unwrap();
        });
        let tf = flops / deq_tot_us / 1e6;
        best_deq_tf[bi] = tf;
        println!(
            "  C{b_bits} Decode-Once + i8 NAX : {deq_tot_us:7.1} us (deq {deq_only_us:5.1} us) | {tf:5.2} TF"
        );
    }

    // -------------------------------------------------------------------------
    // 3. Bonus Track-A Silicon Probes (FP8 E4M3 NAX + 16-bit vs 32-bit ALU K4)
    // -------------------------------------------------------------------------
    println!("\n--- 3. Bonus Track-A Silicon Probes ---");
    let pipe_fp8 = b
        .pipeline(
            &def_dir,
            &Instance {
                templates: &[
                    ("TM", TemplateValue::Int(64)),
                    ("TN", TemplateValue::Int(64)),
                    ("NSG", TemplateValue::Int(4)),
                    ("IS_FP8", TemplateValue::Int(1)),
                ],
                inputs: &[
                    (Elem::F16, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();
    let fp8_w = common::upload_bytes(
        &b,
        Elem::U8,
        &rand_bytes(&mut rng, n_pf as usize * k_pf as usize)
            .into_iter()
            .map(|v| v & 0xBF) // keep finite E4M3 values
            .collect::<Vec<_>>(),
    );
    let (fp8_us, _) = time_batched_us(&b, 1, |batch, _| {
        b.dispatch(
            batch,
            &Launch {
                pipeline: &pipe_fp8,
                inputs: &[
                    Arg::Buf(&x_pf),
                    Arg::Buf(&fp8_w),
                    Arg::Buf(&s_pf),
                    Arg::scalar_i32(m_pf as i32),
                    Arg::scalar_i32(n_pf as i32),
                    Arg::scalar_i32(k_pf as i32),
                ],
                outputs: &[&out_pf],
                grid: [n_pf.div_ceil(64) * 128, m_pf.div_ceil(64), 1],
                group: [128, 1, 1],
            },
        )
        .unwrap();
    });
    println!(
        "  Direct half x metal_fp8_e4m3_format NAX (M=2048): {fp8_us:7.1} us | {:5.2} TF",
        flops / fp8_us / 1e6
    );

    let k4_bank_bytes = (n_dec as usize) * (k_dec as usize) / 2;
    let mut k4_banks: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
    let mut k4_s: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
    for _ in 0..n_banks {
        k4_banks.push(common::upload_bytes(
            &b,
            Elem::U8,
            &rand_bytes(&mut rng, k4_bank_bytes),
        ));
        k4_s.push(common::upload_bytes(
            &b,
            Elem::F16,
            &encode_f16_le(&rand_scales_f64(&mut rng, n_dec as usize)),
        ));
    }
    let x1 = x8_v.slice(0, k_dec as u64);
    let o1 = out8_v.slice(0, n_dec as u64);
    let w_cnt = f64::from(k_dec) * f64::from(n_dec);
    let k4_bytes = k4_bank_bytes as f64 + f64::from(n_dec) * 2.0;
    for &(mode, label) in &[
        (0i32, "SWAR-32b+FMA (mul1 baseline)"),
        (1i32, "AGX-16b uchar4+deferred     "),
        (2i32, "MCG-style mask/xor+half2    "),
    ] {
        let pipe = b
            .pipeline(
                &def_ta,
                &Instance {
                    templates: &[
                        ("K_DIM", TemplateValue::Int(k_dec as i32)),
                        ("HASH_MODE", TemplateValue::Int(mode)),
                    ],
                    inputs: &[
                        (Elem::F16, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .unwrap();
        let (us, _) = time_batched_us(&b, n_banks, |batch, r| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe,
                    inputs: &[
                        Arg::Buf(&x1),
                        Arg::Buf(&k4_banks[r]),
                        Arg::Buf(&k4_s[r]),
                        Arg::scalar_i32(n_dec as i32),
                    ],
                    outputs: &[&o1],
                    grid: [n_dec.div_ceil(16) * 128, 1, 1],
                    group: [128, 1, 1],
                },
            )
            .unwrap();
        });
        println!(
            "  [M=1 K4] {label}: {us:6.2} us | {:6.1} GB/s | {:7.1} Gw/s",
            k4_bytes / us / 1e3,
            w_cnt / us / 1e3,
        );
    }

    // -------------------------------------------------------------------------
    // 4. Gate C0 Pass / Fail Scorecard
    // -------------------------------------------------------------------------
    println!("\n=== Gate C0 Scorecard ===");
    let pass = |ok: bool| if ok { "PASS" } else { "MISSED" };
    println!(
        "  C0-1 C4 Decode M=1 ({}): {:.1} GB/s ({:.1} Gw/s) vs >= 500 GB/s -> {}",
        best_m1[2].2.trim(),
        best_m1[2].0,
        best_m1[2].1,
        pass(best_m1[2].0 >= 500.0)
    );
    println!(
        "  C0-2 C3 Decode M=1 ({}): {:.1} GB/s ({:.1} Gw/s) vs >= 500 GB/s -> {}",
        best_m1[1].2.trim(),
        best_m1[1].0,
        best_m1[1].1,
        pass(best_m1[1].0 >= 500.0)
    );
    println!(
        "  C0-3 C2 Decode M=1 ({}): {:.1} GB/s ({:.1} Gw/s) vs >= 450 GB/s -> {}",
        best_m1[0].2.trim(),
        best_m1[0].0,
        best_m1[0].1,
        pass(best_m1[0].0 >= 450.0)
    );
    println!(
        "  C0-4 C3/C4 TG-NAX Prefill: C3={:.2} TF, C4={:.2} TF vs >= 45.0 TF -> {}",
        best_tg_tf[1],
        best_tg_tf[2],
        pass(best_tg_tf[1] >= 45.0 && best_tg_tf[2] >= 45.0)
    );
    println!(
        "  C0-5 C3/C4 Decode-Once NAX: C3={:.2} TF, C4={:.2} TF vs >= 55.0 TF -> {}",
        best_deq_tf[1],
        best_deq_tf[2],
        pass(best_deq_tf[1] >= 55.0 && best_deq_tf[2] >= 55.0)
    );
}

#[test]
#[ignore = "Gate C0 Run-2 ceiling diagnosis probe"]
fn cptc_c0_ceiling_probe() {
    let b = common::backend();
    let def_fast = KernelDef {
        name: "cptc_c0_fast_probe",
        lang: Lang::Msl,
        header: format!("{CPTC_HELPERS_MSL}\n{CPTC_FAST_HELPERS_MSL}"),
        body: CPTC_FAST_BODY_MSL.into(),
        inputs: vec!["x", "w", "s", "m_dim", "n_dim"],
        outputs: vec!["out"],
    };

    let (k_dec, n_dec) = (2048u32, 8192u32);
    let n_banks = 16usize;
    let mut rng = SplitMix64::new(0xC0CE_1116);
    let x8_v = common::upload_f32(
        &b,
        Elem::F16,
        &common::rand_normal_f32(&mut rng, 8 * k_dec as usize, 0.5),
    );
    let out8_v = common::alloc_out(&b, Elem::F32, 8 * n_dec as usize);
    let w_cnt = f64::from(k_dec) * f64::from(n_dec);

    println!(
        "=== Gate C0 Run-2 Ceiling Diagnosis (K={k_dec} -> N={n_dec}, {n_banks} cold banks) ==="
    );
    for &b_bits in &[2i32, 4] {
        let bank_bytes = (n_dec as usize) * (k_dec as usize) * (b_bits as usize) / 8;
        let mut w_banks: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
        let mut s_banks: Vec<View<MetalBackend>> = Vec::with_capacity(n_banks);
        for _ in 0..n_banks {
            w_banks.push(common::upload_bytes(
                &b,
                Elem::U8,
                &rand_bytes(&mut rng, bank_bytes),
            ));
            s_banks.push(common::upload_bytes(
                &b,
                Elem::F16,
                &encode_f16_le(&rand_scales_f64(&mut rng, n_dec as usize)),
            ));
        }
        let bytes_read = bank_bytes as f64 + f64::from(n_dec) * 2.0;

        for &(opt, label) in &[
            (1i32, "V1: half4 FMA + ulong + 2-mul LUT     "),
            (2i32, "V2: half4 FMA + uint32 + 2-mul LUT    "),
            (3i32, "V3: half4 FMA + uint32 + 1-mul K32 LUT"),
            (4i32, "V4: half4 FMA + uint32 + 1-mul NO-LUT "),
        ] {
            for &m in &[1u32, 8] {
                let pipe = b
                    .pipeline(
                        &def_fast,
                        &Instance {
                            templates: &[
                                ("K_DIM", TemplateValue::Int(k_dec as i32)),
                                ("B_BITS", TemplateValue::Int(b_bits)),
                                ("ROWS", TemplateValue::Int(m as i32)),
                                ("OPT", TemplateValue::Int(opt)),
                            ],
                            inputs: &[
                                (Elem::F16, false),
                                (Elem::U8, false),
                                (Elem::F16, false),
                                (Elem::I32, true),
                                (Elem::I32, true),
                            ],
                            outputs: &[Elem::F32],
                        },
                    )
                    .unwrap();
                let xm = x8_v.slice(0, m as u64 * k_dec as u64);
                let om = out8_v.slice(0, m as u64 * n_dec as u64);
                let (us, _) = time_batched_us(&b, n_banks, |batch, r| {
                    b.dispatch(
                        batch,
                        &Launch {
                            pipeline: &pipe,
                            inputs: &[
                                Arg::Buf(&xm),
                                Arg::Buf(&w_banks[r]),
                                Arg::Buf(&s_banks[r]),
                                Arg::scalar_i32(m as i32),
                                Arg::scalar_i32(n_dec as i32),
                            ],
                            outputs: &[&om],
                            grid: [n_dec.div_ceil(16) * 128, 1, 1],
                            group: [128, 1, 1],
                        },
                    )
                    .unwrap();
                });
                let gbs = bytes_read / us / 1e3;
                let gws = w_cnt / us / 1e3;
                println!(
                    "  [M={m} C{b_bits}] {label}: {us:6.2} us | {gbs:6.1} GB/s | {gws:7.1} Gw/s (eff {:7.1})",
                    f64::from(m) * gws
                );
            }
        }
    }
}
