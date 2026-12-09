//! Track 2c & 2d tests: double-narrow INT8-activation NAX prefill (`T4`, `T8`, algebraic `T6`,
//! `SplitT8T6T4` MoE, uniform `T4`/`T8` MoE) and strict `0-ULP` indirect MoE bucket compaction.

#![cfg(target_os = "macos")]

mod common;

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, metal};
use hrnax_format::Tier;
use hrnax_kernels::{
    HrnaxDenseLinear, HrnaxExpertBank, HrnaxKernels, HrnaxRouted, HrnaxSplitExpertBank,
    HrnaxSplitProj, HrnaxT6DenseLinear, HwClass, KernelOpts, Phase, RotatedInput,
};
use hrnax_ref::{
    SplitMix64, pack_i4_le, pack_t6_le, quantize_row_i4, quantize_row_i8, quantize_row_t6,
};

fn quantize_rot_f16_cpu(x_f16_vals: &[f32], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; rows * k];
    let mut sx = vec![0.0f32; rows];
    for m in 0..rows {
        let row = &x_f16_vals[m * k..(m + 1) * k];
        let mx = row.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let sc = if mx > 0.0 { mx / 127.0 } else { 0.0 };
        let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
        sx[m] = sc;
        for j in 0..k {
            let v = (row[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            q[m * k + j] = v;
        }
    }
    (q, sx)
}

#[test]
fn dense_t4_t8_t6_int8_prefill_matches_exact_int8_oracle_and_tracks_f16() {
    let b = Arc::new(metal().expect("Metal backend"));
    let k_f16 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
        .expect("hrnax")
        .with_prefill_int8(false);
    if k_f16.hw_class() != HwClass::Nax {
        return;
    }
    let k_i8 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
        .expect("hrnax")
        .with_prefill_int8(true);

    let rows = 96u32;
    let k_dim = 512u32;
    let n_dim = 260u32; // multiple of 4, non-multiple of 64 to exercise tail + aligned paths
    let mut rng = SplitMix64::new(0x55AA_1234);

    // Hadamard-rotated-like Gaussian activations (bounded crest factor, exact F16 values).
    let x_raw = common::rand_normal_f32(&mut rng, (rows * k_dim) as usize, 0.5);
    let x_f16_bytes = host::encode_f32(Elem::F16, &x_raw);
    let x_f16 = host::decode_f32(Elem::F16, &x_f16_bytes);
    let c_vals: Vec<f32> = (0..rows as usize)
        .map(|m| {
            0.5 * x_f16[m * k_dim as usize..(m + 1) * k_dim as usize]
                .iter()
                .sum::<f32>()
        })
        .collect();
    let (x_q_cpu, sx_cpu) = quantize_rot_f16_cpu(&x_f16, rows as usize, k_dim as usize);

    let x_v = common::upload_f32(&b, Elem::F16, &x_f16);
    let c_v = common::upload_f32(&b, Elem::F32, &c_vals);
    let su_v = common::upload_f32(&b, Elem::F16, &vec![1.0f32; k_dim as usize]);
    let rot = RotatedInput {
        x_rot: &x_v,
        c: &c_v,
    };

    let w_f64: Vec<f64> = (0..(n_dim * k_dim) as usize)
        .map(|_| rng.normal_f64() * 0.25)
        .collect();

    // 1. Dense T4 & T8 across F32 and BF16 outputs.
    for tier in [Tier::T4, Tier::T8] {
        let (q_all, s_raw) = match tier {
            Tier::T4 => quantize_row_i4(&w_f64, n_dim as usize, k_dim as usize),
            Tier::T8 => quantize_row_i8(&w_f64, n_dim as usize, k_dim as usize),
        };
        let s_f32 = host::decode_f32(Elem::F16, &host::encode_f32(Elem::F16, &s_raw));
        let w_bytes: Vec<u8> = match tier {
            Tier::T4 => pack_i4_le(&q_all),
            Tier::T8 => q_all.iter().map(|&v| v as u8).collect(),
        };
        let lin = HrnaxDenseLinear {
            w: common::upload_bytes(&b, Elem::U8, &w_bytes),
            s: common::upload_f32(&b, Elem::F16, &s_f32),
            su: su_v.clone(),
            in_features: k_dim,
            out_features: n_dim,
            tier,
        };

        let mut want_i8 = vec![0.0f64; (rows * n_dim) as usize];
        for m in 0..rows as usize {
            for n in 0..n_dim as usize {
                let mut dot = 0i64;
                for j in 0..k_dim as usize {
                    dot += i64::from(x_q_cpu[m * k_dim as usize + j])
                        * i64::from(q_all[n * k_dim as usize + j]);
                }
                want_i8[m * n_dim as usize + n] = f64::from(s_f32[n])
                    * (f64::from(dot as f32) * f64::from(sx_cpu[m]) + f64::from(c_vals[m]));
            }
        }

        for out_elem in [Elem::F32, Elem::BF16] {
            let out_i8 = common::alloc_out(&b, out_elem, (rows * n_dim) as usize);
            let out_f16 = common::alloc_out(&b, out_elem, (rows * n_dim) as usize);
            let mut batch = b.begin();
            k_i8.project_prerotated(&mut batch, &lin, rot, rows, Phase::Prefill, &out_i8)
                .unwrap();
            k_f16
                .project_prerotated(&mut batch, &lin, rot, rows, Phase::Prefill, &out_f16)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let got_i8 = common::read_f32(&b, &out_i8);
            let got_f16: Vec<f64> = common::read_f32(&b, &out_f16)
                .into_iter()
                .map(f64::from)
                .collect();
            let err_oracle = common::rel_rms(&got_i8, &want_i8);
            let err_vs_f16 = common::rel_rms(&got_i8, &got_f16);
            let bar_oracle = if out_elem == Elem::F32 { 1e-5 } else { 5e-3 };
            assert!(
                err_oracle <= bar_oracle,
                "dense {tier:?} i8 out={out_elem:?} oracle rel_rms={err_oracle:.3e} > {bar_oracle:.3e}"
            );
            assert!(
                err_vs_f16 <= 1.2e-2,
                "dense {tier:?} i8 vs f16 out={out_elem:?} rel_rms={err_vs_f16:.3e}"
            );
        }
    }

    // 2. Dense T6 algebraic (4*(i8 x i4) + (u8 x u2) - 128*u2_sum) on macOS 27+.
    if b.caps().os_version.0 >= 27 {
        let (q_hi, q_lo, s_raw) = quantize_row_t6(&w_f64, n_dim as usize, k_dim as usize);
        let s_f32 = host::decode_f32(Elem::F16, &host::encode_f32(Elem::F16, &s_raw));
        let (w_hi, w_lo) = pack_t6_le(&q_hi, &q_lo);
        let lin_t6 = HrnaxT6DenseLinear {
            w_hi: common::upload_bytes(&b, Elem::U8, &w_hi),
            w_lo: common::upload_bytes(&b, Elem::U8, &w_lo),
            s: common::upload_f32(&b, Elem::F16, &s_f32),
            su: su_v,
            in_features: k_dim,
            out_features: n_dim,
        };
        let mut want_t6 = vec![0.0f64; (rows * n_dim) as usize];
        for m in 0..rows as usize {
            for n in 0..n_dim as usize {
                let mut dot = 0i64;
                for j in 0..k_dim as usize {
                    let q6 = 4 * i64::from(q_hi[n * k_dim as usize + j])
                        + i64::from(q_lo[n * k_dim as usize + j]);
                    dot += i64::from(x_q_cpu[m * k_dim as usize + j]) * q6;
                }
                want_t6[m * n_dim as usize + n] = f64::from(s_f32[n])
                    * (f64::from(dot as f32) * f64::from(sx_cpu[m]) + f64::from(c_vals[m]));
            }
        }
        let out_t6 = common::alloc_out(&b, Elem::F32, (rows * n_dim) as usize);
        let mut batch = b.begin();
        k_i8.project_t6_prerotated(&mut batch, &lin_t6, rot, rows, Phase::Prefill, &out_t6)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got_t6 = common::read_f32(&b, &out_t6);
        let err_t6 = common::rel_rms(&got_t6, &want_t6);
        assert!(
            err_t6 <= 1e-5,
            "algebraic T6 i8 oracle rel_rms={err_t6:.3e} > 1e-5"
        );
    }
}

#[test]
fn split_and_uniform_moe_int8_prefill_and_indirect_bucket_zero_ulp() {
    let b = Arc::new(metal().expect("Metal backend"));
    let k_f16 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
        .expect("hrnax")
        .with_prefill_int8(false);
    if k_f16.hw_class() != HwClass::Nax {
        return;
    }
    let k_i8 = HrnaxKernels::new(Arc::clone(&b), KernelOpts::default())
        .expect("hrnax")
        .with_prefill_int8(true);

    let experts = 12u32;
    let counts = [4u32, 4u32, 4u32]; // T8, T6, T4
    let hidden = 512u32;
    let inter = 256u32;
    let topk = 4u32;
    let mut rng = SplitMix64::new(0xC0DE_9876);

    let make_split_proj = |rng: &mut SplitMix64, n: u32, k: u32| -> HrnaxSplitProj<_> {
        let mut w8 = Vec::new();
        let mut w6h = Vec::new();
        let mut w6l = Vec::new();
        let mut w4 = Vec::new();
        let mut s_all = Vec::new();
        for e in 0..experts {
            let w_e: Vec<f64> = (0..(n * k) as usize)
                .map(|_| rng.normal_f64() * 0.2)
                .collect();
            if e < counts[0] {
                let (q, sc) = quantize_row_i8(&w_e, n as usize, k as usize);
                w8.extend(q.iter().map(|&v| v as u8));
                s_all.extend_from_slice(&sc);
            } else if e < counts[0] + counts[1] {
                let (qh, ql, sc) = quantize_row_t6(&w_e, n as usize, k as usize);
                let (hi, lo) = pack_t6_le(&qh, &ql);
                w6h.extend_from_slice(&hi);
                w6l.extend_from_slice(&lo);
                s_all.extend_from_slice(&sc);
            } else {
                let (q, sc) = quantize_row_i4(&w_e, n as usize, k as usize);
                w4.extend_from_slice(&pack_i4_le(&q));
                s_all.extend_from_slice(&sc);
            }
        }
        HrnaxSplitProj {
            counts: [counts[0], counts[1], counts[2], 0],
            w_t8: Some(common::upload_bytes(&b, Elem::U8, &w8)),
            w_t6_hi: Some(common::upload_bytes(&b, Elem::U8, &w6h)),
            w_t6_lo: Some(common::upload_bytes(&b, Elem::U8, &w6l)),
            w_t4: Some(common::upload_bytes(&b, Elem::U8, &w4)),
            w_t3: None,
            t4_codec: hrnax_kernels::BaseExpertCodec::T4,
            t3_codec: None,
            s: common::upload_f32(&b, Elem::F16, &s_all),
        }
    };

    let split_bank = HrnaxSplitExpertBank {
        experts,
        hidden,
        inter,
        gate_up: make_split_proj(&mut rng, 2 * inter, hidden),
        gate_up_su: common::upload_f32(&b, Elem::F16, &vec![1.0f32; hidden as usize]),
        down: make_split_proj(&mut rng, hidden, inter),
        down_su: common::upload_f32(&b, Elem::F16, &vec![1.0f32; (experts * inter) as usize]),
    };

    // 1. Strict 0-ULP indirect bucketed decode check: M=1 vs M=8 with shared experts!
    let rows_dec = 8u32;
    let x_dec = common::rand_normal_f32(&mut rng, (rows_dec * hidden) as usize, 0.4);
    // Deliberately share experts across rows so active_buckets << nslots (=32)!
    let mut ids_dec = Vec::with_capacity((rows_dec * topk) as usize);
    for r in 0..rows_dec {
        let base = (r % 2) * 4;
        for j in 0..topk {
            ids_dec.push((base + j) % experts);
        }
    }
    let w_dec = vec![0.25f32; (rows_dec * topk) as usize];
    let x_dec_v = common::upload_f32(&b, Elem::F16, &x_dec);
    let ids_dec_v = common::upload_u32(&b, &ids_dec);
    let w_dec_v = common::upload_f32(&b, Elem::F32, &w_dec);
    let out_m8 = common::alloc_out(&b, Elem::F32, (rows_dec * hidden) as usize);
    {
        let mut batch = b.begin();
        k_f16
            .routed_split(
                &mut batch,
                &split_bank,
                &HrnaxRouted {
                    x: &x_dec_v,
                    rows: rows_dec,
                    ids: &ids_dec_v,
                    weights: &w_dec_v,
                    topk,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out_m8,
                },
                Phase::Decode,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    let got_m8 = common::read_f32(&b, &out_m8);
    for r in 0..rows_dec {
        let xr = x_dec_v.slice(u64::from(r) * u64::from(hidden), u64::from(hidden));
        let ir = ids_dec_v.slice(u64::from(r) * u64::from(topk), u64::from(topk));
        let wr = w_dec_v.slice(u64::from(r) * u64::from(topk), u64::from(topk));
        let out_m1 = common::alloc_out(&b, Elem::F32, hidden as usize);
        let mut batch = b.begin();
        k_f16
            .routed_split(
                &mut batch,
                &split_bank,
                &HrnaxRouted {
                    x: &xr,
                    rows: 1,
                    ids: &ir,
                    weights: &wr,
                    topk,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out_m1,
                },
                Phase::Decode,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got_m1 = common::read_f32(&b, &out_m1);
        let row_slice = &got_m8[(r * hidden) as usize..((r + 1) * hidden) as usize];
        for j in 0..hidden as usize {
            assert_eq!(
                got_m1[j].to_bits(),
                row_slice[j].to_bits(),
                "SplitT8T6T4 indirect bucket M=8 vs M=1 bit mismatch at row={r} j={j}"
            );
        }
    }

    // 2. SplitT8T6T4 INT8-activation NAX prefill vs F16 prefill (M=64, nslots=256).
    let rows_p = 64u32;
    let x_p = common::rand_normal_f32(&mut rng, (rows_p * hidden) as usize, 0.4);
    let ids_p: Vec<u32> = (0..(rows_p * topk) as usize)
        .map(|i| ((i * 7 + 3) % experts as usize) as u32)
        .collect();
    let w_p = vec![0.25f32; (rows_p * topk) as usize];
    let x_p_v = common::upload_f32(&b, Elem::F16, &x_p);
    let ids_p_v = common::upload_u32(&b, &ids_p);
    let w_p_v = common::upload_f32(&b, Elem::F32, &w_p);
    let out_p_f16 = common::alloc_out(&b, Elem::F32, (rows_p * hidden) as usize);
    let out_p_i8 = common::alloc_out(&b, Elem::F32, (rows_p * hidden) as usize);
    {
        let mut batch = b.begin();
        k_f16
            .routed_split(
                &mut batch,
                &split_bank,
                &HrnaxRouted {
                    x: &x_p_v,
                    rows: rows_p,
                    ids: &ids_p_v,
                    weights: &w_p_v,
                    topk,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    out: &out_p_f16,
                },
                Phase::Prefill,
            )
            .unwrap();
        k_i8.routed_split(
            &mut batch,
            &split_bank,
            &HrnaxRouted {
                x: &x_p_v,
                rows: rows_p,
                ids: &ids_p_v,
                weights: &w_p_v,
                topk,
                gate_cap: 0.0,
                up_cap: 0.0,
                out: &out_p_i8,
            },
            Phase::Prefill,
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    let ref_f16: Vec<f64> = common::read_f32(&b, &out_p_f16)
        .into_iter()
        .map(f64::from)
        .collect();
    let got_i8 = common::read_f32(&b, &out_p_i8);
    let rms_split = common::rel_rms(&got_i8, &ref_f16);
    assert!(
        rms_split <= 2.5e-2,
        "SplitT8T6T4 INT8 prefill vs F16 rel_rms={rms_split:.3e}"
    );

    // 3. Uniform T4 bank INT8-activation NAX prefill vs F16 prefill.
    let mut gu_w = Vec::new();
    let mut gu_s = Vec::new();
    let mut dn_w = Vec::new();
    let mut dn_s = Vec::new();
    for _ in 0..experts {
        let gu_f64: Vec<f64> = (0..(2 * inter * hidden) as usize)
            .map(|_| rng.normal_f64() * 0.2)
            .collect();
        let (q, sc) = quantize_row_i4(&gu_f64, (2 * inter) as usize, hidden as usize);
        gu_w.extend_from_slice(&pack_i4_le(&q));
        gu_s.extend_from_slice(&sc);

        let dn_f64: Vec<f64> = (0..(hidden * inter) as usize)
            .map(|_| rng.normal_f64() * 0.2)
            .collect();
        let (q, sc) = quantize_row_i4(&dn_f64, hidden as usize, inter as usize);
        dn_w.extend_from_slice(&pack_i4_le(&q));
        dn_s.extend_from_slice(&sc);
    }
    let t4_bank = HrnaxExpertBank {
        experts,
        hidden,
        inter,
        tier: Tier::T4,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: common::upload_bytes(&b, Elem::U8, &gu_w),
        gate_up_s: common::upload_f32(&b, Elem::F16, &gu_s),
        gate_up_su: common::upload_f32(&b, Elem::F16, &vec![1.0f32; hidden as usize]),
        down_w: common::upload_bytes(&b, Elem::U8, &dn_w),
        down_s: common::upload_f32(&b, Elem::F16, &dn_s),
        down_su: common::upload_f32(&b, Elem::F16, &vec![1.0f32; (experts * inter) as usize]),
    };
    {
        let mut batch = b.begin();
        k_f16
            .routed(
                &mut batch,
                &t4_bank,
                &HrnaxRouted {
                    x: &x_p_v,
                    rows: rows_p,
                    ids: &ids_p_v,
                    weights: &w_p_v,
                    topk,
                    gate_cap: 4.0,
                    up_cap: 25.0,
                    out: &out_p_f16,
                },
                Phase::Prefill,
            )
            .unwrap();
        k_i8.routed(
            &mut batch,
            &t4_bank,
            &HrnaxRouted {
                x: &x_p_v,
                rows: rows_p,
                ids: &ids_p_v,
                weights: &w_p_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out_p_i8,
            },
            Phase::Prefill,
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    let ref_t4: Vec<f64> = common::read_f32(&b, &out_p_f16)
        .into_iter()
        .map(f64::from)
        .collect();
    let got_t4 = common::read_f32(&b, &out_p_i8);
    let rms_t4 = common::rel_rms(&got_t4, &ref_t4);
    assert!(
        rms_t4 <= 2.5e-2,
        "Uniform T4 MoE INT8 prefill vs F16 rel_rms={rms_t4:.3e}"
    );
}
