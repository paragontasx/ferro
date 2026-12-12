//! Parity, 0-ULP invariance, and Gate G0 synthetic M5 Max silicon microbenchmarks for Qwen4-35B-A3B
//! `hrnax-v6` (`T6` dense + contiguous `SplitT8T6T4` MoE + `BF16` `hfull_only` + Zipf `248K` head).
//!
//! Zero real model weights are loaded — all tensors are synthetic PRNG draws.
//!
//! Run parity tests:
//!   `cargo test -p hrnax-kernels --test bench_qwen4_g0`
//! Run Gate G0 silicon microbench (quiet machine, 0 compilers):
//!   `cargo test -p hrnax-kernels --release --test bench_qwen4_g0 -- --ignored --nocapture`

mod common;

use std::time::Instant;

use gpu_rt::{Backend, Elem, MetalBackend};
use hrnax_format::Tier;
use hrnax_kernels::{
    BaseExpertCodec, HrnaxDenseLinear, HrnaxExpertBank, HrnaxRouted, HrnaxSplitExpertBank,
    HrnaxSplitProj, HrnaxT6DenseLinear, HrnaxZipfHead, HwClass, Phase, RotatedInput,
};
use hrnax_ref::{
    SplitMix64, encode_f16_le, f16_round_f64, full_row_rotate_f64, matmul_row_f64,
    matmul_row_t6_packed_f64, pack_i4_le, pack_t6_le, quantize_row_i4, quantize_row_i8,
    quantize_row_t6, row_mid_riser_scalar_f64,
};

const WARMUP: usize = 5;
const ITERS: usize = 35;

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

struct T6DenseFixture {
    lin: HrnaxT6DenseLinear<MetalBackend>,
    w_hi: Vec<u8>,
    w_lo: Vec<u8>,
    s_f64: Vec<f64>,
}

fn quant_t6_dense_fixture(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    k: u32,
    n: u32,
) -> T6DenseFixture {
    let (ku, nu) = (k as usize, n as usize);
    let w_f64: Vec<f64> = (0..nu * ku).map(|_| rng.normal_f64() * 0.08).collect();
    let (q_hi, q_lo, s_f32) = quantize_row_t6(&w_f64, nu, ku);
    let (w_hi, w_lo) = pack_t6_le(&q_hi, &q_lo);
    let s_f64: Vec<f64> = s_f32.iter().map(|&v| f64::from(v)).collect();
    let su_f64 = common::rand_su_f64(rng, ku);
    let lin = HrnaxT6DenseLinear {
        w_hi: common::upload_bytes(b, Elem::U8, &w_hi),
        w_lo: common::upload_bytes(b, Elem::U8, &w_lo),
        s: common::upload_bytes(b, Elem::F16, &encode_f16_le(&s_f64)),
        su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&su_f64)),
        in_features: k,
        out_features: n,
    };
    lin.check().expect("valid T6 dense fixture");
    T6DenseFixture {
        lin,
        w_hi,
        w_lo,
        s_f64,
    }
}

fn quant_split_proj_fixture(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    counts: [u32; 3],
    k: u32,
    n: u32,
) -> (HrnaxSplitProj<MetalBackend>, Vec<i8>, Vec<f64>) {
    let [n8, n6, n4] = counts;
    let e_tot = (n8 + n6 + n4) as usize;
    let (ku, nu) = (k as usize, n as usize);

    let mut q_all = Vec::with_capacity(e_tot * nu * ku);
    let mut s_all = Vec::with_capacity(e_tot * nu);

    let mut w8_bytes = Vec::new();
    let mut w6_hi_bytes = Vec::new();
    let mut w6_lo_bytes = Vec::new();
    let mut w4_bytes = Vec::new();

    for e in 0..e_tot {
        let w_f64: Vec<f64> = (0..nu * ku).map(|_| rng.normal_f64() * 0.06).collect();
        if e < n8 as usize {
            let (q, s) = quantize_row_i8(&w_f64, nu, ku);
            w8_bytes.extend(q.iter().map(|&v| v as u8));
            q_all.extend_from_slice(&q);
            s_all.extend(s.iter().map(|&v| f64::from(v)));
        } else if e < (n8 + n6) as usize {
            let (qh, ql, s) = quantize_row_t6(&w_f64, nu, ku);
            let (wh, wl) = pack_t6_le(&qh, &ql);
            w6_hi_bytes.extend_from_slice(&wh);
            w6_lo_bytes.extend_from_slice(&wl);
            for (&h, &l) in qh.iter().zip(ql.iter()) {
                q_all.push((h << 2) | (l as i8));
            }
            s_all.extend(s.iter().map(|&v| f64::from(v)));
        } else {
            let (q, s) = quantize_row_i4(&w_f64, nu, ku);
            w4_bytes.extend_from_slice(&pack_i4_le(&q));
            q_all.extend_from_slice(&q);
            s_all.extend(s.iter().map(|&v| f64::from(v)));
        }
    }

    let proj = HrnaxSplitProj {
        counts: [counts[0], counts[1], counts[2], 0],
        w_t8: (n8 > 0).then(|| common::upload_bytes(b, Elem::U8, &w8_bytes)),
        w_t6_hi: (n6 > 0).then(|| common::upload_bytes(b, Elem::U8, &w6_hi_bytes)),
        w_t6_lo: (n6 > 0).then(|| common::upload_bytes(b, Elem::U8, &w6_lo_bytes)),
        w_t4: (n4 > 0).then(|| common::upload_bytes(b, Elem::U8, &w4_bytes)),
        w_t3: None,
        t4_codec: BaseExpertCodec::T4,
        t3_codec: None,
        s: common::upload_bytes(b, Elem::F16, &encode_f16_le(&s_all)),
    };
    proj.check(e_tot as u32, k, n).expect("valid split proj");
    (proj, q_all, s_all)
}

fn quant_split_bank_fixture(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    gu_counts: [u32; 3],
    dn_counts: [u32; 3],
    hidden: u32,
    inter: u32,
) -> (HrnaxSplitExpertBank<MetalBackend>, common::BankOracle) {
    let experts = gu_counts[0] + gu_counts[1] + gu_counts[2];
    assert_eq!(experts, dn_counts[0] + dn_counts[1] + dn_counts[2]);
    let (gate_up, gu_q, gu_s) = quant_split_proj_fixture(b, rng, gu_counts, hidden, 2 * inter);
    let (down, dn_q, dn_s) = quant_split_proj_fixture(b, rng, dn_counts, inter, hidden);
    let gu_su = common::rand_su_f64(rng, hidden as usize);
    let dn_su = common::rand_su_f64(rng, experts as usize * inter as usize);

    let bank = HrnaxSplitExpertBank {
        experts,
        hidden,
        inter,
        gate_up,
        gate_up_su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&gu_su)),
        down,
        down_su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&dn_su)),
    };
    bank.check().expect("valid split bank");

    let oracle = common::BankOracle {
        experts: experts as usize,
        hidden: hidden as usize,
        inter: inter as usize,
        gu_q,
        gu_s,
        gu_su,
        dn_q,
        dn_s,
        dn_su,
    };
    (bank, oracle)
}

#[test]
fn t6_dense_parity_and_zero_ulp() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    let k_simd = common::kernels(&b, Some(HwClass::Simd));
    let mut rng = SplitMix64::new(0x7601_0001);

    for &(k, n) in &[(128u32, 128u32), (256, 300), (512, 256), (2048, 256)] {
        let T6DenseFixture {
            lin,
            w_hi,
            w_lo,
            s_f64,
        } = quant_t6_dense_fixture(&b, &mut rng, k, n);

        // 1. Decode parity + strict 0-ULP invariance M=1 == M=8 == M=16.
        let (x16, c16, x16_f64) = common::make_rotated_input_f16(&b, &mut rng, 16, k);
        let want16 =
            matmul_row_t6_packed_f64(&x16_f64, &w_hi, &w_lo, &s_f64, 16, n as usize, k as usize);

        let out16 = common::alloc_out(&b, Elem::F32, 16 * n as usize);
        let mut batch = b.begin();
        k_nax
            .project_t6_prerotated(
                &mut batch,
                &lin,
                RotatedInput {
                    x_rot: &x16,
                    c: &c16,
                },
                16,
                Phase::Decode,
                &out16,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got16 = common::read_f32(&b, &out16);
        let rms16 = common::rel_rms(&got16, &want16);
        assert!(rms16 <= 2e-5, "T6 decode K={k} N={n} rel_rms={rms16:.3e}");

        // Compare M=8 and M=1 row-by-row for 0-ULP bit identity with M=16.
        let out8 = common::alloc_out(&b, Elem::F32, 8 * n as usize);
        let mut batch = b.begin();
        let x8 = x16.slice(0, 8 * u64::from(k));
        let c8 = c16.slice(0, 8);
        k_nax
            .project_t6_prerotated(
                &mut batch,
                &lin,
                RotatedInput { x_rot: &x8, c: &c8 },
                8,
                Phase::Decode,
                &out8,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got8 = common::read_f32(&b, &out8);
        for i in 0..got8.len() {
            assert_eq!(
                got8[i].to_bits(),
                got16[i].to_bits(),
                "T6 0-ULP mismatch M=8 vs M=16 at K={k} N={n} idx={i}"
            );
        }

        for row in [0usize, 5, 15] {
            let out1 = common::alloc_out(&b, Elem::F32, n as usize);
            let xr = x16.slice((row * k as usize) as u64, u64::from(k));
            let cr = c16.slice(row as u64, 1);
            let mut batch = b.begin();
            k_nax
                .project_t6_prerotated(
                    &mut batch,
                    &lin,
                    RotatedInput { x_rot: &xr, c: &cr },
                    1,
                    Phase::Decode,
                    &out1,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let got1 = common::read_f32(&b, &out1);
            let base = row * n as usize;
            for j in 0..n as usize {
                assert_eq!(
                    got1[j].to_bits(),
                    got16[base + j].to_bits(),
                    "T6 0-ULP mismatch M=1 vs M=16 at K={k} N={n} row={row} col={j}"
                );
            }
        }

        // 2. Prefill parity across M = 7, 16, 33, 128 on NAX + SIMD fallback (plus BF16 out).
        for &(m, out_elem, tol) in &[
            (7u32, Elem::F32, 2e-5),
            (16, Elem::F32, 2e-5),
            (33, Elem::F32, 2e-5),
            (128, Elem::F32, 2e-5),
            (33, Elem::BF16, 4e-3),
        ] {
            let (xm, cm, xm_f64) = common::make_rotated_input_f16(&b, &mut rng, m, k);
            let want = matmul_row_t6_packed_f64(
                &xm_f64, &w_hi, &w_lo, &s_f64, m as usize, n as usize, k as usize,
            );
            for (label, kern) in [("nax", &k_nax), ("simd", &k_simd)] {
                let out = common::alloc_out(&b, out_elem, m as usize * n as usize);
                let mut batch = b.begin();
                kern.project_t6_prerotated(
                    &mut batch,
                    &lin,
                    RotatedInput { x_rot: &xm, c: &cm },
                    m,
                    Phase::Prefill,
                    &out,
                )
                .unwrap();
                b.wait(b.commit(batch)).unwrap();
                let got = common::read_f32(&b, &out);
                let rms = common::rel_rms(&got, &want);
                assert!(
                    rms <= tol,
                    "T6 prefill ({label}) K={k} N={n} M={m} out={out_elem:?} rel_rms={rms:.3e}"
                );
            }
        }
    }
}

#[test]
fn split_moe_parity_zero_ulp_and_asymmetry() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    let k_simd = common::kernels(&b, Some(HwClass::Simd));
    let mut rng = SplitMix64::new(0x7602_0002);

    struct SplitCase {
        name: &'static str,
        gu_c: [u32; 3],
        dn_c: [u32; 3],
        hidden: u32,
        inter: u32,
    }
    let configs = [
        SplitCase {
            name: "q1_t8_t6",
            gu_c: [2, 6, 0],
            dn_c: [2, 6, 0],
            hidden: 512,
            inter: 256,
        },
        SplitCase {
            name: "s1_t8_t6_t4",
            gu_c: [2, 2, 4],
            dn_c: [2, 2, 4],
            hidden: 512,
            inter: 256,
        },
        SplitCase {
            name: "t6_only",
            gu_c: [0, 8, 0],
            dn_c: [0, 8, 0],
            hidden: 256,
            inter: 128,
        },
        SplitCase {
            name: "asym_gu_dn",
            gu_c: [2, 4, 2],
            dn_c: [4, 4, 0],
            hidden: 512,
            inter: 256,
        },
    ];

    for &SplitCase {
        name,
        gu_c,
        dn_c,
        hidden,
        inter,
    } in &configs
    {
        let (bank, oracle) = quant_split_bank_fixture(&b, &mut rng, gu_c, dn_c, hidden, inter);
        let experts = bank.experts;
        let topk = 4u32;

        // Decode: M=16 with intentional shared-expert collisions across all tiers.
        let rows = 16u32;
        let x_raw = common::rand_normal_f32(&mut rng, rows as usize * hidden as usize, 0.5);
        let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
        let x_view = common::upload_f32(&b, Elem::BF16, &x_raw);

        let mut ids_host = Vec::with_capacity((rows * topk) as usize);
        let mut wts_host = Vec::with_capacity((rows * topk) as usize);
        for r in 0..rows {
            // Force collisions on expert 0 (T8), middle (T6), and last (T4/T6).
            ids_host.push(0);
            ids_host.push((r % 3) + 1);
            ids_host.push(((r * 3) % (experts - 2)) + 2);
            ids_host.push(experts - 1);
            wts_host.extend_from_slice(&[0.40, 0.30, 0.20, 0.10]);
        }
        let ids_v = common::upload_u32(&b, &ids_host);
        let wts_v = common::upload_f32(&b, Elem::F32, &wts_host);

        let want = oracle.forward_f64(
            &x_f64,
            rows as usize,
            &ids_host,
            &wts_host,
            topk as usize,
            0.0,
            0.0,
        );

        let out16 = common::alloc_out(&b, Elem::F32, rows as usize * hidden as usize);
        let mut batch = b.begin();
        k_nax
            .routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &x_view,
                    rows,
                    ids: &ids_v,
                    weights: &wts_v,
                    topk,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out16,
                },
                Phase::Decode,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got16 = common::read_f32(&b, &out16);
        let rms16 = common::rel_rms(&got16, &want);
        assert!(rms16 <= 2e-4, "{name} decode M=16 rel_rms={rms16:.3e}");

        // Strict 0-ULP invariance: M=8 and M=1 vs M=16.
        let out8 = common::alloc_out(&b, Elem::F32, 8 * hidden as usize);
        let mut batch = b.begin();
        let x8 = x_view.slice(0, 8 * u64::from(hidden));
        let ids8 = ids_v.slice(0, 8 * u64::from(topk));
        let wts8 = wts_v.slice(0, 8 * u64::from(topk));
        k_nax
            .routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &x8,
                    rows: 8,
                    ids: &ids8,
                    weights: &wts8,
                    topk,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out8,
                },
                Phase::Decode,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got8 = common::read_f32(&b, &out8);
        for i in 0..got8.len() {
            assert_eq!(
                got8[i].to_bits(),
                got16[i].to_bits(),
                "{name} split MoE 0-ULP mismatch M=8 vs M=16 at idx={i}"
            );
        }

        for r in [0usize, 7, 15] {
            let out1 = common::alloc_out(&b, Elem::F32, hidden as usize);
            let xr = x_view.slice((r * hidden as usize) as u64, u64::from(hidden));
            let idsr = ids_v.slice((r * topk as usize) as u64, u64::from(topk));
            let wtsr = wts_v.slice((r * topk as usize) as u64, u64::from(topk));
            let mut batch = b.begin();
            k_nax
                .routed_split(
                    &mut batch,
                    &bank,
                    &HrnaxRouted {
                        x: &xr,
                        rows: 1,
                        ids: &idsr,
                        weights: &wtsr,
                        topk,
                        gate_cap: 0.0,
                        up_cap: 0.0,
                        out: &out1,
                    },
                    Phase::Decode,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let got1 = common::read_f32(&b, &out1);
            let base = r * hidden as usize;
            for j in 0..hidden as usize {
                assert_eq!(
                    got1[j].to_bits(),
                    got16[base + j].to_bits(),
                    "{name} split MoE 0-ULP mismatch M=1 vs M=16 row={r} col={j}"
                );
            }
        }

        // Prefill: both HwClass::Nax and HwClass::Simd on M=24 (covers edge tiles across all 3 tiers).
        let mp = 24u32;
        let xp_raw = common::rand_normal_f32(&mut rng, mp as usize * hidden as usize, 0.5);
        let xp_f64 = common::round_elem_f64(Elem::BF16, &xp_raw);
        let xp_view = common::upload_f32(&b, Elem::BF16, &xp_raw);
        let mut p_ids = Vec::with_capacity((mp * topk) as usize);
        let mut p_wts = Vec::with_capacity((mp * topk) as usize);
        for r in 0..mp {
            for t in 0..topk {
                p_ids.push((r + t * 2) % experts);
                p_wts.push(0.25);
            }
        }
        let p_ids_v = common::upload_u32(&b, &p_ids);
        let p_wts_v = common::upload_f32(&b, Elem::F32, &p_wts);
        let p_want = oracle.forward_f64(
            &xp_f64,
            mp as usize,
            &p_ids,
            &p_wts,
            topk as usize,
            0.0,
            0.0,
        );

        for (label, kern) in [("nax", &k_nax), ("simd", &k_simd)] {
            let out_p = common::alloc_out(&b, Elem::F32, mp as usize * hidden as usize);
            let mut batch = b.begin();
            kern.routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &xp_view,
                    rows: mp,
                    ids: &p_ids_v,
                    weights: &p_wts_v,
                    topk,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out_p,
                },
                Phase::Prefill,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let got_p = common::read_f32(&b, &out_p);
            let rms_p = common::rel_rms(&got_p, &p_want);
            assert!(
                rms_p <= 2e-4,
                "{name} split MoE prefill ({label}) rel_rms={rms_p:.3e}"
            );
        }
    }
}

#[test]
fn qwen4_bf16_hfull_and_zipf_head_parity() {
    let b = common::backend();
    let kern = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x7603_0003);

    // 1. BF16 hfull_only for Qwen4 widths K = 512, 2048, 4096.
    for &k in &[512u32, 2048, 4096] {
        let rows = 8u32;
        let x_raw = common::rand_normal_f32(&mut rng, rows as usize * k as usize, 0.6);
        let x_f64 = common::round_elem_f64(Elem::BF16, &x_raw);
        let su = common::rand_su_f64(&mut rng, k as usize);
        let x_v = common::upload_f32(&b, Elem::BF16, &x_raw);
        let su_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&su));
        let y_v = common::alloc_out(&b, Elem::F16, rows as usize * k as usize);
        let c_v = common::alloc_out(&b, Elem::F32, rows as usize);
        let mut batch = b.begin();
        kern.hfull_only(&mut batch, &x_v, &su_v, rows, k, &y_v, &c_v)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let mut want = vec![0.0f64; rows as usize * k as usize];
        for r in 0..rows as usize {
            for j in 0..k as usize {
                want[r * k as usize + j] = x_f64[r * k as usize + j] * su[j];
            }
        }
        full_row_rotate_f64(&mut want, k as usize);
        for v in &mut want {
            *v = f16_round_f64(*v);
        }
        let want_c = row_mid_riser_scalar_f64(&want, rows as usize, k as usize);
        let got_y = common::read_f32(&b, &y_v);
        let got_c = common::read_f32(&b, &c_v);
        assert!(common::rel_rms(&got_y, &want) <= 2e-3, "BF16 hfull K={k} y");
        assert!(
            common::rel_rms(&got_c, &want_c) <= 2e-3,
            "BF16 hfull K={k} c"
        );
    }

    // 2. Zipf head with Qwen4 cap=0.0 (no softcap), K=2048, Decode 0-ULP + Prefill.
    let k = 2048u32;
    let n8 = 256u32;
    let n4 = 768u32;
    let vocab = n8 + n4;
    let w8_f64: Vec<f64> = (0..(n8 * k) as usize)
        .map(|_| rng.normal_f64() * 0.05)
        .collect();
    let w4_f64: Vec<f64> = (0..(n4 * k) as usize)
        .map(|_| rng.normal_f64() * 0.05)
        .collect();
    let (q8, s8_f32) = quantize_row_i8(&w8_f64, n8 as usize, k as usize);
    let (q4, s4_f32) = quantize_row_i4(&w4_f64, n4 as usize, k as usize);
    let s8: Vec<f64> = s8_f32.iter().map(|&v| f64::from(v)).collect();
    let s4: Vec<f64> = s4_f32.iter().map(|&v| f64::from(v)).collect();
    let su = common::rand_su_f64(&mut rng, k as usize);
    let perm: Vec<u32> = (0..vocab).rev().collect();
    let head = HrnaxZipfHead {
        w_t8: common::upload_bytes(
            &b,
            Elem::U8,
            &q8.iter().map(|&v| v as u8).collect::<Vec<_>>(),
        ),
        s_t8: common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s8)),
        w_t4: common::upload_bytes(&b, Elem::U8, &pack_i4_le(&q4)),
        s_t4: common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s4)),
        su: common::upload_bytes(&b, Elem::F16, &encode_f16_le(&su)),
        vocab_perm: common::upload_u32(&b, &perm),
        in_features: k,
        vocab_size: vocab,
        t8_rows: n8,
        t4_rows: n4,
        tail_codec: hrnax_format::BaseExpertCodec::T4,
    };
    head.check().unwrap();

    let (x8, c8, x8_f64) = common::make_rotated_input_f16(&b, &mut rng, 8, k);
    let y8_t8 = matmul_row_f64(&x8_f64, &q8, &s8, 8, n8 as usize, k as usize);
    let y8_t4 = matmul_row_f64(&x8_f64, &q4, &s4, 8, n4 as usize, k as usize);
    let mut want = vec![0.0f64; 8 * vocab as usize];
    for r in 0..8 {
        for i in 0..n8 as usize {
            want[r * vocab as usize + perm[i] as usize] = y8_t8[r * n8 as usize + i];
        }
        for i in 0..n4 as usize {
            want[r * vocab as usize + perm[n8 as usize + i] as usize] = y8_t4[r * n4 as usize + i];
        }
    }
    let out8 = common::alloc_out(&b, Elem::F32, 8 * vocab as usize);
    let mut batch = b.begin();
    kern.project_zipf_head_prerotated(
        &mut batch,
        &head,
        RotatedInput { x_rot: &x8, c: &c8 },
        8,
        Phase::Decode,
        vocab,
        0.0,
        &out8,
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();
    let got8 = common::read_f32(&b, &out8);
    let zipf_rms = common::rel_rms(&got8, &want);
    assert!(
        zipf_rms <= 2e-3,
        "Zipf head cap=0 decode rel_rms={zipf_rms:.3e}"
    );

    // 0-ULP M=1 == M=8.
    let out1 = common::alloc_out(&b, Elem::F32, vocab as usize);
    let mut batch = b.begin();
    let x1 = x8.slice(0, u64::from(k));
    let c1 = c8.slice(0, 1);
    kern.project_zipf_head_prerotated(
        &mut batch,
        &head,
        RotatedInput { x_rot: &x1, c: &c1 },
        1,
        Phase::Decode,
        vocab,
        0.0,
        &out1,
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();
    let got1 = common::read_f32(&b, &out1);
    for j in 0..vocab as usize {
        assert_eq!(
            got1[j].to_bits(),
            got8[j].to_bits(),
            "Zipf cap=0 0-ULP col={j}"
        );
    }
}

#[test]
fn mid_softcap_hfull_fp16_overflow_clamps_finite() {
    let b = common::backend();
    let kern = common::kernels(&b, None);
    let inter = 512u32;
    let slots = 2u32;
    // Extreme gate/up values where silu(g)*u = 400*400 = 160,000 > FP16 max 65,504.
    let mut gu = vec![0.0f32; (slots * 2 * inter) as usize];
    for i in 0..(slots * inter) as usize {
        gu[2 * i] = if i % 2 == 0 { 400.0 } else { -400.0 };
        gu[2 * i + 1] = 400.0;
    }
    let gu_v = common::upload_f32(&b, Elem::F32, &gu);
    let sids_v = common::upload_u32(&b, &[0, 0]);
    let su = vec![1.0f64; inter as usize];
    let su_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&su));
    let y_v = common::alloc_out(&b, Elem::F16, (slots * inter) as usize);
    let c_v = common::alloc_out(&b, Elem::F32, slots as usize);
    let mut batch = b.begin();
    kern.mid_softcap_hfull(
        &mut batch, &gu_v, &sids_v, &su_v, slots, inter, 0.0, 0.0, &y_v, &c_v,
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();
    let got_y = common::read_f32(&b, &y_v);
    let got_c = common::read_f32(&b, &c_v);
    assert!(
        got_y.iter().all(|v| v.is_finite()),
        "FP16 SwiGLU clamp produced non-finite y"
    );
    assert!(
        got_c.iter().all(|v| v.is_finite()),
        "FP16 SwiGLU clamp produced non-finite c"
    );
}

// ------------------------------------------------------------------ Gate G0 Silicon Microbench

fn rand_bytes(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for c in out.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    out
}

fn const_f16_bytes(len: usize, val: f32) -> Vec<u8> {
    let b2 = half::f16::from_f32(val).to_le_bytes();
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        out.extend_from_slice(&b2);
    }
    out
}

fn make_fast_t6_dense(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    k: u32,
    n: u32,
) -> HrnaxT6DenseLinear<MetalBackend> {
    let w_hi = rand_bytes(rng, n as usize * (k as usize / 2));
    let w_lo = rand_bytes(rng, n as usize * (k as usize / 4));
    let lin = HrnaxT6DenseLinear {
        w_hi: common::upload_bytes(b, Elem::U8, &w_hi),
        w_lo: common::upload_bytes(b, Elem::U8, &w_lo),
        s: common::upload_bytes(b, Elem::F16, &const_f16_bytes(n as usize, 0.004)),
        su: common::upload_bytes(b, Elem::F16, &const_f16_bytes(k as usize, 1.0)),
        in_features: k,
        out_features: n,
    };
    lin.check().unwrap();
    lin
}

fn make_fast_dense(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    k: u32,
    n: u32,
) -> HrnaxDenseLinear<MetalBackend> {
    let w = rand_bytes(rng, n as usize * tier.row_bytes(k) as usize);
    let lin = HrnaxDenseLinear {
        w: common::upload_bytes(b, Elem::U8, &w),
        s: common::upload_bytes(b, Elem::F16, &const_f16_bytes(n as usize, 0.004)),
        su: common::upload_bytes(b, Elem::F16, &const_f16_bytes(k as usize, 1.0)),
        in_features: k,
        out_features: n,
        tier,
    };
    lin.check().unwrap();
    lin
}

fn make_fast_split_proj(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    counts: [u32; 3],
    k: u32,
    n: u32,
) -> HrnaxSplitProj<MetalBackend> {
    let [n8, n6, n4] = counts;
    let e = (n8 + n6 + n4) as usize;
    let (ku, nu) = (k as usize, n as usize);
    let proj = HrnaxSplitProj {
        counts: [counts[0], counts[1], counts[2], 0],
        w_t8: (n8 > 0)
            .then(|| common::upload_bytes(b, Elem::U8, &rand_bytes(rng, n8 as usize * nu * ku))),
        w_t6_hi: (n6 > 0).then(|| {
            common::upload_bytes(b, Elem::U8, &rand_bytes(rng, n6 as usize * nu * (ku / 2)))
        }),
        w_t6_lo: (n6 > 0).then(|| {
            common::upload_bytes(b, Elem::U8, &rand_bytes(rng, n6 as usize * nu * (ku / 4)))
        }),
        w_t4: (n4 > 0).then(|| {
            common::upload_bytes(b, Elem::U8, &rand_bytes(rng, n4 as usize * nu * (ku / 2)))
        }),
        w_t3: None,
        t4_codec: BaseExpertCodec::T4,
        t3_codec: None,
        s: common::upload_bytes(b, Elem::F16, &const_f16_bytes(e * nu, 0.003)),
    };
    proj.check(e as u32, k, n).unwrap();
    proj
}

fn make_fast_split_bank(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    counts: [u32; 3],
    hidden: u32,
    inter: u32,
) -> HrnaxSplitExpertBank<MetalBackend> {
    let experts = counts[0] + counts[1] + counts[2];
    let bank = HrnaxSplitExpertBank {
        experts,
        hidden,
        inter,
        gate_up: make_fast_split_proj(b, rng, counts, hidden, 2 * inter),
        gate_up_su: common::upload_bytes(b, Elem::F16, &const_f16_bytes(hidden as usize, 1.0)),
        down: make_fast_split_proj(b, rng, counts, inter, hidden),
        down_su: common::upload_bytes(
            b,
            Elem::F16,
            &const_f16_bytes(experts as usize * inter as usize, 1.0),
        ),
    };
    bank.check().unwrap();
    bank
}

fn make_fast_uniform_bank(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    experts: u32,
    hidden: u32,
    inter: u32,
) -> HrnaxExpertBank<MetalBackend> {
    let e = experts as usize;
    let h = hidden as usize;
    let i = inter as usize;
    let bank = HrnaxExpertBank {
        experts,
        hidden,
        inter,
        tier,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: common::upload_bytes(
            b,
            Elem::U8,
            &rand_bytes(rng, e * 2 * i * tier.row_bytes(hidden) as usize),
        ),
        gate_up_s: common::upload_bytes(b, Elem::F16, &const_f16_bytes(e * 2 * i, 0.003)),
        gate_up_su: common::upload_bytes(b, Elem::F16, &const_f16_bytes(h, 1.0)),
        down_w: common::upload_bytes(
            b,
            Elem::U8,
            &rand_bytes(rng, e * h * tier.row_bytes(inter) as usize),
        ),
        down_s: common::upload_bytes(b, Elem::F16, &const_f16_bytes(e * h, 0.003)),
        down_su: common::upload_bytes(b, Elem::F16, &const_f16_bytes(e * i, 1.0)),
    };
    bank.check().unwrap();
    bank
}

fn active_bytes_for_experts(ids: &[u32], counts: [u32; 3], hidden: u32, inter: u32) -> (u64, u64) {
    let mut uniq: Vec<u32> = ids.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let [n8, n6, _n4] = counts;
    let w_per_exp = 3u64 * u64::from(hidden) * u64::from(inter);
    let s_per_exp = (2 * u64::from(inter) + u64::from(hidden)) * 2;
    let mut bytes = 0u64;
    let mut weights = 0u64;
    for &e in &uniq {
        let bpe_num = if e < n8 {
            8u64
        } else if e < n8 + n6 {
            6u64
        } else {
            4u64
        };
        bytes += (w_per_exp * bpe_num) / 8 + s_per_exp;
        weights += w_per_exp;
    }
    (bytes, weights)
}

#[test]
#[ignore = "Gate G0 synthetic M5 Max silicon microbenchmark (run in --release on quiet machine)"]
fn gate_g0_qwen4_synthetic_m5_max() {
    let b = common::backend();
    let kern = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x4730_9400);

    println!("=== Gate G0: Qwen4-35B-A3B Synthetic M5 Max Microbench (0 real weights) ===");
    println!(
        "hw_class={} warmup={WARMUP} iters={ITERS}",
        kern.hw_class().name()
    );

    // -------------------------------------------------------------- 1. Dense T6 vs T8 vs T4 NAX Prefill
    println!("\n[1] Dense NAX Prefill (M=2048, F32 out)");
    for &(k, n) in &[(2048u32, 2048u32), (2048, 8192)] {
        let m = 2048u32;
        let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
        let (x, c, _) = common::make_rotated_input_f16(&b, &mut rng, m, k);
        let out = common::alloc_out(&b, Elem::F32, m as usize * n as usize);

        let lin_t8 = make_fast_dense(&b, &mut rng, Tier::T8, k, n);
        let lin_t6 = make_fast_t6_dense(&b, &mut rng, k, n);
        let lin_t4 = make_fast_dense(&b, &mut rng, Tier::T4, k, n);

        let (g8, w8) = time_batched_us(&b, 4, |batch, _| {
            kern.project_prerotated(
                batch,
                &lin_t8,
                RotatedInput { x_rot: &x, c: &c },
                m,
                Phase::Prefill,
                &out,
            )
            .unwrap();
        });
        let (g6, w6) = time_batched_us(&b, 4, |batch, _| {
            kern.project_t6_prerotated(
                batch,
                &lin_t6,
                RotatedInput { x_rot: &x, c: &c },
                m,
                Phase::Prefill,
                &out,
            )
            .unwrap();
        });
        let (g4, w4) = time_batched_us(&b, 4, |batch, _| {
            kern.project_prerotated(
                batch,
                &lin_t4,
                RotatedInput { x_rot: &x, c: &c },
                m,
                Phase::Prefill,
                &out,
            )
            .unwrap();
        });
        println!(
            "  [{k}->{n}] T8: gpu={g8:7.1}us wall={w8:7.1}us ({:5.1} TF) | T6: gpu={g6:7.1}us wall={w6:7.1}us ({:5.1} TF) | T4: gpu={g4:7.1}us wall={w4:7.1}us ({:5.1} TF)",
            flops / (g8 * 1e6),
            flops / (g6 * 1e6),
            flops / (g4 * 1e6),
        );
    }

    // -------------------------------------------------------------- 2. Dense T6 vs T8 Decode (Cold DRAM)
    println!(
        "\n[2] Dense Decode Cold-DRAM (K=2048 -> N=8192, 16 disjoint banks = 256 MiB T8 / 192 MiB T6)"
    );
    {
        let (k, n) = (2048u32, 8192u32);
        let nbanks = 16usize;
        let t8_banks: Vec<_> = (0..nbanks)
            .map(|_| make_fast_dense(&b, &mut rng, Tier::T8, k, n))
            .collect();
        let t6_banks: Vec<_> = (0..nbanks)
            .map(|_| make_fast_t6_dense(&b, &mut rng, k, n))
            .collect();
        for &m in &[1u32, 8] {
            let (x, c, _) = common::make_rotated_input_f16(&b, &mut rng, m, k);
            let out = common::alloc_out(&b, Elem::F32, m as usize * n as usize);
            let (g8, _) = time_batched_us(&b, nbanks, |batch, r| {
                kern.project_prerotated(
                    batch,
                    &t8_banks[r],
                    RotatedInput { x_rot: &x, c: &c },
                    m,
                    Phase::Decode,
                    &out,
                )
                .unwrap();
            });
            let (g6, _) = time_batched_us(&b, nbanks, |batch, r| {
                kern.project_t6_prerotated(
                    batch,
                    &t6_banks[r],
                    RotatedInput { x_rot: &x, c: &c },
                    m,
                    Phase::Decode,
                    &out,
                )
                .unwrap();
            });
            let b8 = (n as f64) * (k as f64);
            let b6 = (n as f64) * (k as f64) * 0.75;
            println!(
                "  M={m}: T8 gpu={g8:6.1}us ({:5.1} GB/s) | T6 gpu={g6:6.1}us ({:5.1} GB/s, {:.2}x vs T8)",
                b8 / (g8 * 1e3),
                b6 / (g6 * 1e3),
                g8 / g6
            );
        }
    }

    // -------------------------------------------------------------- 3. Qwen4 MoE Decode (H=2048, I=512, E=256, topk=8)
    println!(
        "\n[3] Qwen4 MoE Decode Cold-DRAM (H=2048, I=512, E=256, topk=8, cap=0, 24 disjoint steps)"
    );
    {
        let (h, inter, experts, topk) = (2048u32, 512u32, 256u32, 8u32);
        // 3 separate banks x 8 disjoint expert sets per bank = 24 cold steps (~360 MiB+ touched, steady-state GPU clock).
        let nbanks = 3usize;
        let reps = 24usize;
        let (x1, c1, _) = common::make_rotated_input_f16(&b, &mut rng, 1, h);
        let (x8, c8, _) = common::make_rotated_input_f16(&b, &mut rng, 8, h);
        let (mid1, cmid1, _) = common::make_rotated_input_f16(&b, &mut rng, topk, inter);
        let gu1_out = common::alloc_out(&b, Elem::F32, (topk * 2 * inter) as usize);
        let dn1_out = common::alloc_out(&b, Elem::F32, (topk * h) as usize);
        let out1 = common::alloc_out(&b, Elem::F32, h as usize);
        let out8 = common::alloc_out(&b, Elem::F32, 8 * h as usize);
        let wts1 = common::upload_f32(&b, Elem::F32, &vec![0.125f32; topk as usize]);
        let wts8 = common::upload_f32(&b, Elem::F32, &vec![0.125f32; (8 * topk) as usize]);

        // Pre-build realistic routing IDs:
        // M=1: 8 distinct experts (e.g. Q1: 3 T8 + 5 T6; S1: 2 T8 + 2 T6 + 4 T4)
        // M=8: 64 slots hitting D=32 distinct experts (realistic Zipf reuse = 2.0x)
        let build_ids_m1 = |counts: [u32; 3], step: usize| -> Vec<u32> {
            let [n8, n6, n4] = counts;
            let mut ids = Vec::with_capacity(8);
            let k8 = if n6 == 0 && n4 == 0 {
                8
            } else if n8 >= 8 {
                3.min(n8 as usize)
            } else if n8 > 0 {
                2.min(n8 as usize)
            } else {
                0
            };
            let k6 = if n6 == 0 {
                0
            } else if n4 == 0 {
                8 - k8
            } else {
                2.min(n6 as usize)
            };
            let k4 = 8 - k8 - k6;
            for j in 0..k8 {
                ids.push(((step * 3 + j) as u32) % n8);
            }
            for j in 0..k6 {
                ids.push(n8 + (((step * 17 + j * 7) as u32) % n6));
            }
            for j in 0..k4 {
                ids.push(n8 + n6 + (((step * 19 + j * 11) as u32) % n4));
            }
            ids
        };
        let build_ids_m8 = |counts: [u32; 3], step: usize| -> Vec<u32> {
            let [n8, n6, n4] = counts;
            // Construct D=32 distinct experts: hot pool + tail pool, distributed across 8 rows x 8 topk = 64 slots.
            let mut pool = Vec::with_capacity(32);
            let p8 = if n8 == 256 { 32 } else { (n8 as usize).min(6) };
            let p6 = if n6 == 0 {
                0
            } else if n4 == 0 {
                32 - p8
            } else {
                (n6 as usize).min(10)
            };
            let p4 = 32 - p8 - p6;
            for j in 0..p8 {
                pool.push(((step * 5 + j) as u32) % n8);
            }
            for j in 0..p6 {
                pool.push(n8 + (((step * 13 + j * 3) as u32) % n6));
            }
            for j in 0..p4 {
                pool.push(n8 + n6 + (((step * 17 + j * 5) as u32) % n4));
            }
            let mut ids = Vec::with_capacity(64);
            for r in 0..8usize {
                for t in 0..8usize {
                    // First 4 slots hit hot half (2x reuse), last 4 hit full 32-expert pool (distinct=32).
                    let idx = if t < 4 {
                        (r * 2 + t) % 16
                    } else {
                        16 + ((r * 4 + (t - 4)) % 16)
                    };
                    ids.push(pool[idx]);
                }
            }
            ids
        };

        // Baseline uniform T4 (existing HrnaxExpertBank) for direct comparison.
        {
            let banks: Vec<_> = (0..nbanks)
                .map(|_| make_fast_uniform_bank(&b, &mut rng, Tier::T4, experts, h, inter))
                .collect();
            let ids1_v: Vec<_> = (0..reps)
                .map(|s| common::upload_u32(&b, &build_ids_m1([0, 0, 256], s)))
                .collect();
            let ids8_h: Vec<_> = (0..reps).map(|s| build_ids_m8([0, 0, 256], s)).collect();
            let ids8_v: Vec<_> = ids8_h.iter().map(|v| common::upload_u32(&b, v)).collect();
            let (g1, _) = time_batched_us(&b, reps, |batch, r| {
                kern.routed_prerotated(
                    batch,
                    &banks[r % nbanks],
                    RotatedInput { x_rot: &x1, c: &c1 },
                    1,
                    &ids1_v[r],
                    &wts1,
                    topk,
                    0.0,
                    0.0,
                    Phase::Decode,
                    &out1,
                )
                .unwrap();
            });
            let (g8, _) = time_batched_us(&b, reps, |batch, r| {
                kern.routed_prerotated(
                    batch,
                    &banks[r % nbanks],
                    RotatedInput { x_rot: &x8, c: &c8 },
                    8,
                    &ids8_v[r],
                    &wts8,
                    topk,
                    0.0,
                    0.0,
                    Phase::Decode,
                    &out8,
                )
                .unwrap();
            });
            let (b1, w1) =
                active_bytes_for_experts(&build_ids_m1([0, 0, 256], 0), [0, 0, 256], h, inter);
            let (b8, w8) = active_bytes_for_experts(&ids8_h[0], [0, 0, 256], h, inter);
            println!(
                "  Uniform-T4 (existing): M=1(D=8)  gpu={g1:6.1}us {:5.1} GB/s {:5.1} Gw/s | M=8(D=32) gpu={g8:6.1}us {:5.1} GB/s {:5.1} Gw/s",
                b1 as f64 / (g1 * 1e3),
                w1 as f64 / (g1 * 1e3),
                b8 as f64 / (g8 * 1e3),
                w8 as f64 / (g8 * 1e3),
            );
        }

        // Contiguous SplitT8T6T4 across all key Qwen4 configs.
        let split_cfgs: &[(&str, [u32; 3])] = &[
            ("Split-T4  [0,0,256]", [0, 0, 256]),
            ("Split-T6  [0,256,0]", [0, 256, 0]),
            ("Split-T8  [256,0,0]", [256, 0, 0]),
            ("Q1-128G  [20,236,0]", [20, 236, 0]),
            ("S1-32G   [8,28,220]", [8, 28, 220]),
        ];
        for &(label, counts) in split_cfgs {
            let banks: Vec<_> = (0..nbanks)
                .map(|_| make_fast_split_bank(&b, &mut rng, counts, h, inter))
                .collect();
            let ids1_h: Vec<_> = (0..reps).map(|s| build_ids_m1(counts, s)).collect();
            let ids8_h: Vec<_> = (0..reps).map(|s| build_ids_m8(counts, s)).collect();
            let ids1_v: Vec<_> = ids1_h.iter().map(|v| common::upload_u32(&b, v)).collect();
            let ids8_v: Vec<_> = ids8_h.iter().map(|v| common::upload_u32(&b, v)).collect();
            let (g1_gemv, _) = time_batched_us(&b, reps, |batch, r| {
                let bank = &banks[r % nbanks];
                kern.split_moe_m1_proj(
                    batch,
                    &bank.gate_up,
                    &x1,
                    &c1,
                    &ids1_v[r],
                    topk,
                    h,
                    2 * inter,
                    false,
                    &gu1_out,
                )
                .unwrap();
                kern.split_moe_m1_proj(
                    batch, &bank.down, &mid1, &cmid1, &ids1_v[r], topk, inter, h, true, &dn1_out,
                )
                .unwrap();
            });
            let (g1, _) = time_batched_us(&b, reps, |batch, r| {
                kern.routed_split_prerotated(
                    batch,
                    &banks[r % nbanks],
                    RotatedInput { x_rot: &x1, c: &c1 },
                    1,
                    &ids1_v[r],
                    &wts1,
                    topk,
                    0.0,
                    0.0,
                    Phase::Decode,
                    &out1,
                )
                .unwrap();
            });
            let (g8, _) = time_batched_us(&b, reps, |batch, r| {
                kern.routed_split_prerotated(
                    batch,
                    &banks[r % nbanks],
                    RotatedInput { x_rot: &x8, c: &c8 },
                    8,
                    &ids8_v[r],
                    &wts8,
                    topk,
                    0.0,
                    0.0,
                    Phase::Decode,
                    &out8,
                )
                .unwrap();
            });
            let (b1, w1) = active_bytes_for_experts(&ids1_h[0], counts, h, inter);
            let (b8, w8) = active_bytes_for_experts(&ids8_h[0], counts, h, inter);
            println!(
                "  {label}: M=1 gemv={g1_gemv:5.1}us ({:5.1} GB/s) chain={g1:5.1}us ({:5.1} GB/s, {:5.1} Gw/s) | M=8(D=32) chain={g8:6.1}us ({:5.1} GB/s, {:5.1} Gw/s)",
                b1 as f64 / (g1_gemv * 1e3),
                b1 as f64 / (g1 * 1e3),
                w1 as f64 / (g1 * 1e3),
                b8 as f64 / (g8 * 1e3),
                w8 as f64 / (g8 * 1e3),
            );
        }
    }

    // -------------------------------------------------------------- 4. Qwen4 MoE NAX Prefill (M=2048, 16,384 slots)
    println!("\n[4] Qwen4 MoE NAX Prefill (M=2048, topk=8 -> 16,384 slots, H=2048, I=512, E=256)");
    {
        let (m, h, inter, experts, topk) = (2048u32, 2048u32, 512u32, 256u32, 8u32);
        let nslots = m * topk;
        // Total MoE GEMM FLOPs: 16,384 slots * (2*H*(2*I) + 2*I*H) = 16,384 * 6 * H * I.
        let flops = f64::from(nslots) * 6.0 * f64::from(h) * f64::from(inter);
        let (xm, cm, _) = common::make_rotated_input_f16(&b, &mut rng, m, h);
        let out_m = common::alloc_out(&b, Elem::F32, m as usize * h as usize);
        let wts_m = common::upload_f32(&b, Elem::F32, &vec![0.125f32; nslots as usize]);

        // Realistic Zipf-ish routing: top 20 experts get ~30% of slots, remaining 236 share ~70%.
        let mut ids_host = Vec::with_capacity(nslots as usize);
        for slot in 0..nslots as usize {
            let e = if slot % 10 < 3 {
                (slot / 3) % 20
            } else {
                20 + ((slot * 7 + slot / 13) % (experts as usize - 20))
            };
            ids_host.push(e as u32);
        }
        let (sorted, order) = hrnax_kernels::sort_slots(&ids_host);
        let sids_v = common::upload_u32(&b, &sorted);
        let ord_v = common::upload_i32(&b, &order);

        // Baseline existing T4 HrnaxExpertBank.
        {
            let bank = make_fast_uniform_bank(&b, &mut rng, Tier::T4, experts, h, inter);
            let (gp, wp) = time_batched_us(&b, 2, |batch, _| {
                kern.routed_prefill_sorted_prerotated(
                    batch,
                    &bank,
                    RotatedInput { x_rot: &xm, c: &cm },
                    m,
                    &wts_m,
                    topk,
                    0.0,
                    0.0,
                    &sids_v,
                    &ord_v,
                    &out_m,
                )
                .unwrap();
            });
            println!(
                "  Uniform-T4 (existing): gpu={gp:7.1}us wall={wp:7.1}us ({:5.1} TF eff)",
                flops / (gp * 1e6)
            );
        }

        // Pre-plan sorted tiles once to isolate pure GEMM TFLOPs vs full 6-kernel chain TFLOPs.
        let (tm, tn, nsg) = hrnax_kernels::split::choose_split_prefill_nax_tile(nslots, experts);
        let max_tiles = nslots.min(nslots.div_ceil(tm) + experts);
        let mut tile_exp_h = vec![0u32; max_tiles as usize];
        let mut tile_off_h = vec![0u32; max_tiles as usize];
        let mut tile_len_h = vec![0u32; max_tiles as usize];
        let mut ntiles = 0usize;
        let mut i = 0usize;
        while i < sorted.len() {
            let e = sorted[i];
            let mut j = i + 1;
            while j < sorted.len() && sorted[j] == e {
                j += 1;
            }
            let mut off = i;
            while off < j {
                let len = (j - off).min(tm as usize);
                tile_exp_h[ntiles] = e;
                tile_off_h[ntiles] = off as u32;
                tile_len_h[ntiles] = len as u32;
                ntiles += 1;
                off += len;
            }
            i = j;
        }
        let tile_exp_v = common::upload_u32(&b, &tile_exp_h);
        let tile_off_v = common::upload_u32(&b, &tile_off_h);
        let tile_len_v = common::upload_u32(&b, &tile_len_h);
        let (xs_gu, cs_gu, _) = common::make_rotated_input_f16(&b, &mut rng, nslots, h);
        let (xs_dn, cs_dn, _) = common::make_rotated_input_f16(&b, &mut rng, nslots, inter);
        let gu_out_s = common::alloc_out(&b, Elem::F32, nslots as usize * 2 * inter as usize);
        let dn_out_s = common::alloc_out(&b, Elem::F32, nslots as usize * h as usize);

        for &(label, counts) in &[
            ("Split-T4  [0,0,256]", [0, 0, 256]),
            ("Split-T6  [0,256,0]", [0, 256, 0]),
            ("Q1-128G  [20,236,0]", [20, 236, 0]),
            ("S1-32G   [8,28,220]", [8, 28, 220]),
        ] {
            let bank = make_fast_split_bank(&b, &mut rng, counts, h, inter);
            let (gg, _) = time_batched_us(&b, 2, |batch, _| {
                kern.split_moe_prefill_proj(
                    batch,
                    &bank.gate_up,
                    &xs_gu,
                    &cs_gu,
                    &tile_exp_v,
                    &tile_off_v,
                    &tile_len_v,
                    max_tiles,
                    tm,
                    tn,
                    nsg,
                    h,
                    2 * inter,
                    &gu_out_s,
                )
                .unwrap();
                kern.split_moe_prefill_proj(
                    batch,
                    &bank.down,
                    &xs_dn,
                    &cs_dn,
                    &tile_exp_v,
                    &tile_off_v,
                    &tile_len_v,
                    max_tiles,
                    tm,
                    tn,
                    nsg,
                    inter,
                    h,
                    &dn_out_s,
                )
                .unwrap();
            });
            let (gp, wp) = time_batched_us(&b, 2, |batch, _| {
                kern.routed_split_prefill_sorted_prerotated(
                    batch,
                    &bank,
                    RotatedInput { x_rot: &xm, c: &cm },
                    m,
                    &wts_m,
                    topk,
                    0.0,
                    0.0,
                    &sids_v,
                    &ord_v,
                    &out_m,
                )
                .unwrap();
            });
            println!(
                "  {label}: gemm={gg:7.1}us ({:5.1} TF) | chain={gp:7.1}us wall={wp:7.1}us ({:5.1} TF eff)",
                flops / (gg * 1e6),
                flops / (gp * 1e6),
            );
        }
    }

    // -------------------------------------------------------------- 5. BF16 hfull_only (K = 512, 2048, 4096)
    println!("\n[5] hfull_only on BF16 inputs (K = 512, 2048, 4096)");
    for &k in &[512u32, 2048, 4096] {
        let su = common::upload_bytes(&b, Elem::F16, &const_f16_bytes(k as usize, 1.0));
        for &m in &[1u32, 8] {
            let x = common::upload_f32(&b, Elem::BF16, &vec![0.25f32; (m * k) as usize]);
            let y = common::alloc_out(&b, Elem::F16, (m * k) as usize);
            let c = common::alloc_out(&b, Elem::F32, m as usize);
            let (g, _) = time_batched_us(&b, 32, |batch, _| {
                kern.hfull_only(batch, &x, &su, m, k, &y, &c).unwrap();
            });
            println!("  K={k:4} M={m}: gpu={g:5.2}us");
        }
    }

    // -------------------------------------------------------------- 6. Zipf 248,320 Head vs Full T8 Head
    println!(
        "\n[6] Qwen4 248,320 Head Decode (K=2048, cap=0.0): Zipf (16,384 T8 / 231,936 T4) vs Full T8"
    );
    {
        let (k, vocab, n8, n4) = (2048u32, 248_320u32, 16_384u32, 231_936u32);
        let perm: Vec<u32> = (0..vocab).collect();
        let zipf = HrnaxZipfHead {
            w_t8: common::upload_bytes(
                &b,
                Elem::U8,
                &rand_bytes(&mut rng, n8 as usize * k as usize),
            ),
            s_t8: common::upload_bytes(&b, Elem::F16, &const_f16_bytes(n8 as usize, 0.004)),
            w_t4: common::upload_bytes(
                &b,
                Elem::U8,
                &rand_bytes(&mut rng, n4 as usize * (k as usize / 2)),
            ),
            s_t4: common::upload_bytes(&b, Elem::F16, &const_f16_bytes(n4 as usize, 0.004)),
            su: common::upload_bytes(&b, Elem::F16, &const_f16_bytes(k as usize, 1.0)),
            vocab_perm: common::upload_u32(&b, &perm),
            in_features: k,
            vocab_size: vocab,
            t8_rows: n8,
            t4_rows: n4,
            tail_codec: hrnax_format::BaseExpertCodec::T4,
        };
        zipf.check().unwrap();
        let full_t8 = make_fast_dense(&b, &mut rng, Tier::T8, k, vocab);

        let zipf_bytes = zipf.device_bytes() as f64;
        let full_bytes = (vocab as f64) * (k as f64) + (vocab as f64) * 2.0;

        for &m in &[1u32, 8] {
            let (x, c, _) = common::make_rotated_input_f16(&b, &mut rng, m, k);
            let out = common::alloc_out(&b, Elem::F32, m as usize * vocab as usize);
            let (gz, _) = time_batched_us(&b, 4, |batch, _| {
                kern.project_zipf_head_prerotated(
                    batch,
                    &zipf,
                    RotatedInput { x_rot: &x, c: &c },
                    m,
                    Phase::Decode,
                    vocab,
                    0.0,
                    &out,
                )
                .unwrap();
            });
            let (g8, _) = time_batched_us(&b, 4, |batch, _| {
                kern.project_prerotated(
                    batch,
                    &full_t8,
                    RotatedInput { x_rot: &x, c: &c },
                    m,
                    Phase::Decode,
                    &out,
                )
                .unwrap();
            });
            println!(
                "  M={m}: Zipf ({:.1} MiB) gpu={gz:6.1}us ({:5.1} GB/s) | Full-T8 ({:.1} MiB) gpu={g8:6.1}us ({:5.1} GB/s) | speedup={:.2}x",
                zipf_bytes / (1024.0 * 1024.0),
                zipf_bytes / (gz * 1e3),
                full_bytes / (1024.0 * 1024.0),
                full_bytes / (g8 * 1e3),
                g8 / gz,
            );
        }
    }
}

#[test]
#[ignore = "M5 Max A/B: T6 NAX MoE inner loops (64x64x64 vs 64x128x64 vs 64x64x128 vs hybrid 2-term)"]
fn bench_t6_nax_inner_loop() {
    use gpu_rt::{Arg, Instance, KernelDef, Lang, Launch, PipelineHints, TemplateValue, metal};

    let b = metal().expect("Metal backend");
    let mut rng = SplitMix64::new(0x76_0001);

    // Self-contained clean-room T6 MoE prefill A/B kernels:
    //   MODE 0: double-buffered TG int8_t unpack (TN, TK, NSG)
    //   MODE 1: hybrid 2-term: single/double-buf u2 TG int8_t + direct device int4b_format w_hi
    const HEADER: &str = r#"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

inline uint t6_pack4(uint hi16, uint lo8) {
  const uint h_even = ((hi16 & 0x000Fu) << 2) | ((hi16 & 0x0F00u) << 10);
  const uint h_odd = ((hi16 & 0x00F0u) << 6) | ((hi16 & 0xF000u) << 14);
  const uint l_all = (lo8 & 0x03u)
                     | ((lo8 & 0x0Cu) << 6)
                     | ((lo8 & 0x30u) << 12)
                     | ((lo8 & 0xC0u) << 18);
  const uint u = h_even | h_odd | l_all;
  const uint s5 = u & 0x20202020u;
  return u | (s5 << 1) | (s5 << 2);
}

inline uint t6_pack_u2_4(uint lo8) {
  return (lo8 & 0x03u)
         | ((lo8 & 0x0Cu) << 6)
         | ((lo8 & 0x30u) << 12)
         | ((lo8 & 0xC0u) << 18);
}

template <int TN, int TK, int NT>
inline void stage_t6(
    const device uint8_t* w_hi,
    const device uint8_t* w_lo,
    int n0, int n_dim, int k_dim, int kc,
    threadgroup int8_t* dst, uint tid) {
  constexpr uint SEGS_PER_ROW = uint(TK / 16);
  constexpr uint TOTAL_SEGS = uint(TN) * SEGS_PER_ROW;
  const ulong hi_rb = ulong(k_dim / 2);
  const ulong lo_rb = ulong(k_dim / 4);
  for (uint s = tid; s < TOTAL_SEGS; s += uint(NT)) {
    const uint r = s / SEGS_PER_ROW;
    const uint kseg = s - r * SEGS_PER_ROW;
    const int n = n0 + int(r);
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + kseg * 16u);
    if (n < n_dim) {
      const ulong k0 = ulong(kc) * ulong(TK) + ulong(kseg) * 16ul;
      const uint2 hi_w = *reinterpret_cast<const device uint2*>(w_hi + ulong(n) * hi_rb + (k0 >> 1));
      const uint lo_w = *reinterpret_cast<const device uint*>(w_lo + ulong(n) * lo_rb + (k0 >> 2));
      *d4 = uint4(
          t6_pack4(hi_w.x & 0xFFFFu, lo_w & 0xFFu),
          t6_pack4(hi_w.x >> 16, (lo_w >> 8) & 0xFFu),
          t6_pack4(hi_w.y & 0xFFFFu, (lo_w >> 16) & 0xFFu),
          t6_pack4(hi_w.y >> 16, (lo_w >> 24) & 0xFFu));
    } else {
      *d4 = uint4(0u);
    }
  }
}

template <int TN, int TK, int NT>
inline void stage_u2(
    const device uint8_t* w_lo,
    int n0, int n_dim, int k_dim, int kc,
    threadgroup int8_t* dst, uint tid) {
  constexpr uint SEGS_PER_ROW = uint(TK / 16);
  constexpr uint TOTAL_SEGS = uint(TN) * SEGS_PER_ROW;
  const ulong lo_rb = ulong(k_dim / 4);
  for (uint s = tid; s < TOTAL_SEGS; s += uint(NT)) {
    const uint r = s / SEGS_PER_ROW;
    const uint kseg = s - r * SEGS_PER_ROW;
    const int n = n0 + int(r);
    threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst + r * uint(TK) + kseg * 16u);
    if (n < n_dim) {
      const ulong k0 = ulong(kc) * ulong(TK) + ulong(kseg) * 16ul;
      const uint lo_w = *reinterpret_cast<const device uint*>(w_lo + ulong(n) * lo_rb + (k0 >> 2));
      *d4 = uint4(
          t6_pack_u2_4(lo_w & 0xFFu),
          t6_pack_u2_4((lo_w >> 8) & 0xFFu),
          t6_pack_u2_4((lo_w >> 16) & 0xFFu),
          t6_pack_u2_4((lo_w >> 24) & 0xFFu));
    } else {
      *d4 = uint4(0u);
    }
  }
}
"#;
    const BODY: &str = r#"
threadgroup int8_t wt[2 * TN * TK];
const uint ti = threadgroup_position_in_grid.x;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
const int rows_e = int(tile_len[ti]);
if (rows_e <= 0 || n0 >= n_dim) return;
const uint expert = tile_exp[ti];
const uint row0 = tile_off[ti];
const uint tid = thread_index_in_threadgroup;

device half* x_raw = const_cast<device half*>(x_sorted + ulong(row0) * ulong(k_dim));
device half* out_tile = out_sorted + ulong(row0) * ulong(n_dim);
const device half* s_exp = s + ulong(expert) * ulong(n_dim);
const device float* c_tile = c_sorted + ulong(row0);
const device uint8_t* wh = w_hi + ulong(expert) * ulong(n_dim) * ulong(k_dim / 2);
const device uint8_t* wl = w_lo + ulong(expert) * ulong(n_dim) * ulong(k_dim / 4);

using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));

if constexpr (MODE == 0) {
  constexpr auto desc = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  const int chunks = k_dim / TK;
  stage_t6<TN, TK, NSG * 32>(wh, wl, n0, n_dim, k_dim, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      stage_t6<TN, TK, NSG * 32>(wh, wl, n0, n_dim, k_dim, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    op.run(mA, B, acc);
    if (ch + 1 < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = int(idx[1]);
      if (ni < n_dim && mi < rows_e) {
        out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] =
            half(clamp(fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f), -65504.0f, 65504.0f));
      }
    }
  }
} else {
  // Hybrid 2-term: lo (u2 via TG int8_t) + direct device int4b_format hi (0 barriers on hi!)
  constexpr auto desc_lo = matmul2d_descriptor(
      TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_lo, execution_simdgroups<NSG>> op_lo;
  auto acc_lo = op_lo.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc_lo.get_capacity(); ++i) acc_lo[i] = 0.0f;
  const int chunks = k_dim / TK;
  stage_u2<TN, TK, NSG * 32>(wl, n0, n_dim, k_dim, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      stage_u2<TN, TK, NSG * 32>(wl, n0, n_dim, k_dim, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    op_lo.run(mA, B, acc_lo);
    if (ch + 1 < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  using TBh = tensor<device metal::int4b_format, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc_hi = matmul2d_descriptor(
      TM, TN, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc_hi, execution_simdgroups<NSG>> op_hi;
  TBh Bh(const_cast<device uint8_t*>(wh), dextents<int32_t, 2>(k_dim, n_dim));
  auto mBh = Bh.slice(0, n0);
  auto acc_hi = op_hi.template get_destination_cooperative_tensor<TA, TBh, float>();
  op_hi.run(A, mBh, acc_hi);

  #pragma unroll
  for (uint16_t i = 0; i < acc_hi.get_capacity(); ++i) {
    if (acc_hi.is_valid_element(i)) {
      const auto idx = acc_hi.get_multidimensional_index(i);
      const int ni = n0 + int(idx[0]);
      const int mi = int(idx[1]);
      if (ni < n_dim && mi < rows_e) {
        const float q6_dot = fma(4.0f, acc_hi[i], acc_lo[i]);
        out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] =
            half(clamp(fma(float(s_exp[ni]), q6_dot + c_tile[mi], 0.0f), -65504.0f, 65504.0f));
      }
    }
  }
}
"#;
    let def = KernelDef {
        name: "bench_t6_inner",
        lang: Lang::Msl,
        header: HEADER.into(),
        body: BODY.into(),
        inputs: vec![
            "x_sorted", "c_sorted", "w_hi", "w_lo", "s", "tile_exp", "tile_off", "tile_len",
            "n_dim", "k_dim",
        ],
        outputs: vec!["out_sorted"],
    };

    let (e_cnt, h, inter, topk) = (256u32, 2048u32, 512u32, 8u32);
    // Allocate full 256-expert T6 weights for gate_up (402 MiB) & down (201 MiB) -> SLC cold!
    let gu_hi = common::upload_bytes(
        &b,
        Elem::U8,
        &rand_bytes(&mut rng, (e_cnt * 2 * inter * (h / 2)) as usize),
    );
    let gu_lo = common::upload_bytes(
        &b,
        Elem::U8,
        &rand_bytes(&mut rng, (e_cnt * 2 * inter * (h / 4)) as usize),
    );
    let gu_s = common::upload_bytes(
        &b,
        Elem::F16,
        &const_f16_bytes((e_cnt * 2 * inter) as usize, 0.004),
    );
    let dn_hi = common::upload_bytes(
        &b,
        Elem::U8,
        &rand_bytes(&mut rng, (e_cnt * h * (inter / 2)) as usize),
    );
    let dn_lo = common::upload_bytes(
        &b,
        Elem::U8,
        &rand_bytes(&mut rng, (e_cnt * h * (inter / 4)) as usize),
    );
    let dn_s = common::upload_bytes(&b, Elem::F16, &const_f16_bytes((e_cnt * h) as usize, 0.004));

    println!("\n=== M5 Max T6 NAX Inner-Loop A/B (E=256 SLC-cold, 40L projection) ===");
    for &m in &[2048u32, 4096u32] {
        let nslots = m * topk;
        let rows_per_e = nslots / e_cnt; // 64 at M=2048, 128 at M=4096
        let (x_gu, c_gu, _) = common::make_rotated_input_f16(&b, &mut rng, nslots, h);
        let (x_dn, c_dn, _) = common::make_rotated_input_f16(&b, &mut rng, nslots, inter);
        let out_gu_ref = common::alloc_out(&b, Elem::F16, (nslots * 2 * inter) as usize);
        let out_gu = common::alloc_out(&b, Elem::F16, (nslots * 2 * inter) as usize);
        let out_dn = common::alloc_out(&b, Elem::F16, (nslots * h) as usize);

        println!("\n  [M={m}, nslots={nslots}, {rows_per_e} rows/expert]");
        for &(label, mode, tm, tn, tk, nsg) in &[
            (
                "T6-A base   64x64x64/s4   (8K TG)",
                0i32,
                64u32,
                64u32,
                64u32,
                4u32,
            ),
            ("T6-B wideN  64x128x64/s4 (16K TG)", 0, 64, 128, 64, 4),
            ("T6-C wideK  64x64x128/s4 (16K TG)", 0, 64, 64, 128, 4),
            ("T6-G slimK  64x64x32/s4   (4K TG)", 0, 64, 64, 32, 4),
            ("T6-H sg2    64x64x64/s2   (8K TG)", 0, 64, 64, 64, 2),
            ("T6-I m32s2  32x64x64/s2   (8K TG)", 0, 32, 64, 64, 2),
            ("T6-D hyb2   64x64x64/s4   (8K TG)", 1, 64, 64, 64, 4),
            ("T6-E hyb2K  64x64x128/s4 (16K TG)", 1, 64, 64, 128, 4),
            ("T6-F hyb2N  64x128x64/s4 (16K TG)", 1, 64, 128, 64, 4),
        ] {
            // Build uniform tiles for TM
            let mut tile_exp = Vec::new();
            let mut tile_off = Vec::new();
            let mut tile_len = Vec::new();
            for e in 0..e_cnt {
                let mut off = e * rows_per_e;
                let end = off + rows_per_e;
                while off < end {
                    let len = (end - off).min(tm);
                    tile_exp.push(e);
                    tile_off.push(off);
                    tile_len.push(len);
                    off += len;
                }
            }
            let ntiles = tile_exp.len() as u32;
            let te_v = common::upload_u32(&b, &tile_exp);
            let to_v = common::upload_u32(&b, &tile_off);
            let tl_v = common::upload_u32(&b, &tile_len);

            let tg = nsg * 32;
            let hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([tg, 1, 1]),
                max_threads_per_threadgroup: Some(tg),
                persistent: false,
            };
            let templates = [
                ("MODE", TemplateValue::Int(mode)),
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("TK", TemplateValue::Int(tk as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
            ];
            let inputs = [
                (Elem::F16, false),
                (Elem::F32, false),
                (Elem::U8, false),
                (Elem::U8, false),
                (Elem::F16, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::U32, false),
                (Elem::I32, true),
                (Elem::I32, true),
            ];
            let outputs = [Elem::F16];
            let inst = Instance {
                templates: &templates,
                inputs: &inputs,
                outputs: &outputs,
            };
            let pipe = b
                .pipeline_with_hints(&def, &inst, hints)
                .expect("compile T6 bench");
            let dst_gu = if mode == 0 && tn == 64 && tk == 64 {
                &out_gu_ref
            } else {
                &out_gu
            };
            let run_once = |batch: &mut gpu_rt::metal::MetalBatch| {
                b.dispatch(
                    batch,
                    &Launch {
                        pipeline: &pipe,
                        inputs: &[
                            Arg::Buf(&x_gu),
                            Arg::Buf(&c_gu),
                            Arg::Buf(&gu_hi),
                            Arg::Buf(&gu_lo),
                            Arg::Buf(&gu_s),
                            Arg::Buf(&te_v),
                            Arg::Buf(&to_v),
                            Arg::Buf(&tl_v),
                            Arg::scalar_i32((2 * inter) as i32),
                            Arg::scalar_i32(h as i32),
                        ],
                        outputs: &[dst_gu],
                        grid: [ntiles * tg, (2 * inter).div_ceil(tn), 1],
                        group: [tg, 1, 1],
                    },
                )
                .unwrap();
                b.dispatch(
                    batch,
                    &Launch {
                        pipeline: &pipe,
                        inputs: &[
                            Arg::Buf(&x_dn),
                            Arg::Buf(&c_dn),
                            Arg::Buf(&dn_hi),
                            Arg::Buf(&dn_lo),
                            Arg::Buf(&dn_s),
                            Arg::Buf(&te_v),
                            Arg::Buf(&to_v),
                            Arg::Buf(&tl_v),
                            Arg::scalar_i32(h as i32),
                            Arg::scalar_i32(inter as i32),
                        ],
                        outputs: &[&out_dn],
                        grid: [ntiles * tg, h.div_ceil(tn), 1],
                        group: [tg, 1, 1],
                    },
                )
                .unwrap();
            };

            let (g_us, _) = time_batched_us(&b, 1, |batch, _| run_once(batch));
            // Check parity on first 4096 elems vs T6-A baseline
            let mut max_diff = 0.0f32;
            if !(mode == 0 && tn == 64 && tk == 64) {
                let r_vals = common::read_f32(&b, &out_gu_ref);
                let c_vals = common::read_f32(&b, &out_gu);
                for (&rv, &cv) in r_vals.iter().zip(c_vals.iter()).take(8192) {
                    max_diff = max_diff.max((rv - cv).abs());
                }
            }
            let ms_40l = g_us * 40.0 / 1000.0;
            let flops = 2.0
                * f64::from(nslots)
                * (2.0 * f64::from(h) * f64::from(inter) + f64::from(h) * f64::from(inter));
            println!(
                "    {label}: 1L={:6.3} ms | 40L={ms_40l:6.2} ms | {:5.1} TF | max_diff={max_diff:.2e}",
                g_us / 1000.0,
                flops / (g_us * 1e6),
            );
        }
    }
}
