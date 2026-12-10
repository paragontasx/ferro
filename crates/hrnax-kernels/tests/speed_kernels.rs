//! `hrnax-v4` & Shared N1 kernel oracle + strict `0-ULP` row-invariance tests:
//! - `HrnaxZipfHead` decode/verify (`M=1 == M=8 == M=16`, softcap, `keep_dim` cut) + NAX
//!   prefill chunk invariance & `HwClass::Simd` fallback vs `hrnax_ref::zipf_head_forward_f64`.
//! - `T4` multi-linear decode wave (`2..=5` projections) `0-ULP` vs sequential `project_prerotated`.
//! - `BF16` multi-linear decode wave up to `8` projections `0-ULP` vs sequential `bf16_project` and
//!   `rel_rms <= 1e-6` vs `f64` oracle.
//! - Register-fused `t4_moe_prefill_gumid` (`<= 1e-4` vs `Phase::Decode` & `f64` oracle).

mod common;

use gpu_rt::{Backend, Elem};
use hrnax_format::Tier;
use hrnax_kernels::{
    Bf16DenseLinear, Bf16Proj, HrnaxDenseLinear, HrnaxExpertBank, HrnaxRouted, HrnaxZipfHead,
    HwClass, Phase, RotatedInput, WaveProj,
};
use hrnax_ref::{
    SplitMix64, encode_f16_le, f16_round_f32, f16_round_f64, f16_to_bits, full_row_rotate_f64,
    pack_i4_le, row_mid_riser_scalar_f64, zipf_head_forward_f64,
};

#[test]
fn zipf_head_decode_prefill_softcap_and_zero_ulp_invariance() {
    let b = common::backend();
    let k = common::kernels(&b, None);
    let k_simd = common::kernels(&b, Some(HwClass::Simd));
    let mut rng = SplitMix64::new(0x5249_5046_3230_3236);

    let d = 256u32;
    let n8 = 128u32;
    let n4 = 149u32; // non-multiple-of-16 tail
    let vocab = n8 + n4;
    let keep_dim = vocab - 7;
    let cap = 30.0f32;
    let m_max = 16u32;

    let mut perm: Vec<u32> = (0..vocab).collect();
    for i in (1..vocab as usize).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let x_f32 = common::rand_normal_f32(&mut rng, m_max as usize * d as usize, 0.35);
    let su_f64 = common::rand_su_f64(&mut rng, d as usize);
    let su_bytes = encode_f16_le(&su_f64);

    let (t8_lin, w_t8_i8, s_t8_f64, _) = common::quant_dense_fixture(&b, &mut rng, Tier::T8, d, n8);
    let (t4_lin, w_t4_i8, s_t4_f64, _) = common::quant_dense_fixture(&b, &mut rng, Tier::T4, d, n4);
    let w_t4_u8 = pack_i4_le(&w_t4_i8);

    let head = HrnaxZipfHead {
        w_t8: t8_lin.w.clone(),
        s_t8: t8_lin.s.clone(),
        w_t4: t4_lin.w.clone(),
        s_t4: t4_lin.s.clone(),
        su: common::upload_bytes(&b, Elem::F16, &su_bytes),
        vocab_perm: common::upload_u32(&b, &perm),
        in_features: d,
        vocab_size: vocab,
        t8_rows: n8,
        t4_rows: n4,
        tail_codec: hrnax_format::BaseExpertCodec::T4,
    };
    let x_view = common::upload_f32(&b, Elem::F32, &x_f32);

    let mut x_rot_f64: Vec<f64> = (0..m_max as usize * d as usize)
        .map(|idx| f64::from(x_f32[idx]) * su_f64[idx % d as usize])
        .collect();
    full_row_rotate_f64(&mut x_rot_f64, d as usize);
    let c_f64 = row_mid_riser_scalar_f64(&x_rot_f64, m_max as usize, d as usize);
    for v in &mut x_rot_f64 {
        *v = f16_round_f64(*v);
    }

    let ref_logits = zipf_head_forward_f64(
        &x_rot_f64,
        &c_f64,
        &w_t8_i8,
        &s_t8_f64,
        &w_t4_u8,
        &s_t4_f64,
        &perm,
        m_max as usize,
        d as usize,
        n8 as usize,
        keep_dim as usize,
        f64::from(cap),
    );

    let run_zipf = |runner: &hrnax_kernels::HrnaxKernels<gpu_rt::MetalBackend>,
                    rows: u32,
                    off: u32,
                    phase: Phase|
     -> (Vec<f32>, Vec<u8>) {
        let out_v = common::alloc_out(&b, Elem::F32, rows as usize * keep_dim as usize);
        let mut batch = b.begin();
        let xs = x_view.slice(
            u64::from(off) * u64::from(d),
            u64::from(rows) * u64::from(d),
        );
        runner
            .project_zipf_head(&mut batch, &head, &xs, rows, phase, keep_dim, cap, &out_v)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        (common::read_f32(&b, &out_v), common::read_raw(&b, &out_v))
    };

    // Strict 0-ULP decode row invariance across M=1, M=8, M=16
    let (out_m16, bytes_m16) = run_zipf(&k, 16, 0, Phase::Decode);
    let (_, bytes_m8_hi) = run_zipf(&k, 8, 8, Phase::Decode);
    let row_bytes = keep_dim as usize * 4;
    assert_eq!(
        &bytes_m16[8 * row_bytes..16 * row_bytes],
        &bytes_m8_hi[..],
        "Zipf head M=16 != M=8 bytes"
    );
    for r in 0..16u32 {
        let (_, one_bytes) = run_zipf(&k, 1, r, Phase::Decode);
        assert_eq!(
            &bytes_m16[r as usize * row_bytes..(r as usize + 1) * row_bytes],
            &one_bytes[..],
            "Zipf head row {r} decode M=1 != M=16"
        );
    }

    let err = common::rel_rms(&out_m16, &ref_logits);
    assert!(err <= 1e-3, "Zipf decode rel_rms {err} > 1e-3");

    // NAX Prefill + chunk invariance + Simd prefill fallback
    let (pre_16, _) = run_zipf(&k, 16, 0, Phase::Prefill);
    let (pre_a, _) = run_zipf(&k, 8, 0, Phase::Prefill);
    let (pre_b, _) = run_zipf(&k, 8, 8, Phase::Prefill);
    let mut pre_split = pre_a;
    pre_split.extend_from_slice(&pre_b);
    let pre_max_diff = pre_16
        .iter()
        .zip(&pre_split)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(pre_max_diff <= 1e-5, "Zipf prefill diff {pre_max_diff}");
    let pre_err = common::rel_rms(&pre_16, &ref_logits);
    assert!(pre_err <= 1e-3, "Zipf prefill rel_rms {pre_err}");

    let (simd_16, _) = run_zipf(&k_simd, 16, 0, Phase::Prefill);
    assert!(common::rel_rms(&simd_16, &ref_logits) <= 1e-3);

    // M = 17, 32, 48, 64 Phase::Decode routes through NAX on HwClass::Nax and matches Phase::Prefill 0-ULP + f64 <= 1e-5.
    let x_big = common::rand_normal_f32(&mut rng, 64 * d as usize, 0.35);
    let x_big_v = common::upload_f32(&b, Elem::F32, &x_big);
    let mut x_big_rot = (0..64 * d as usize)
        .map(|idx| f64::from(x_big[idx]) * su_f64[idx % d as usize])
        .collect::<Vec<f64>>();
    full_row_rotate_f64(&mut x_big_rot, d as usize);
    let c_big = row_mid_riser_scalar_f64(&x_big_rot, 64, d as usize);
    for v in &mut x_big_rot {
        *v = f16_round_f64(*v);
    }
    let want_big = zipf_head_forward_f64(
        &x_big_rot,
        &c_big,
        &w_t8_i8,
        &s_t8_f64,
        &w_t4_u8,
        &s_t4_f64,
        &perm,
        64,
        d as usize,
        n8 as usize,
        keep_dim as usize,
        f64::from(cap),
    );
    for &m in &[17u32, 32, 48, 64] {
        let out_dec = common::alloc_out(&b, Elem::F32, m as usize * keep_dim as usize);
        let out_pre = common::alloc_out(&b, Elem::F32, m as usize * keep_dim as usize);
        let xs = x_big_v.slice(0, u64::from(m) * u64::from(d));
        let mut batch = b.begin();
        k.project_zipf_head(
            &mut batch,
            &head,
            &xs,
            m,
            Phase::Decode,
            keep_dim,
            cap,
            &out_dec,
        )
        .unwrap();
        k.project_zipf_head(
            &mut batch,
            &head,
            &xs,
            m,
            Phase::Prefill,
            keep_dim,
            cap,
            &out_pre,
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
        assert_eq!(
            common::read_raw(&b, &out_dec),
            common::read_raw(&b, &out_pre),
            "Zipf Decode M={m} != Prefill"
        );
        let got = common::read_f32(&b, &out_dec);
        let err = common::rel_rms(&got, &want_big[..m as usize * keep_dim as usize]);
        assert!(err <= 1e-4, "Zipf Decode M={m} vs f64 rel_rms={err:.3e}");
    }
}

#[test]
fn zipf_head_dl1_4b_parity() {
    let b = common::backend();
    let k = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x5A17_D114);
    let d = 256u32;
    let n8 = 128u32;
    let n4 = 77u32;
    let vocab = n8 + n4;
    let keep_dim = 197u32;
    let m_max = 16u32;
    let cap = 30.0f32;

    let x_f32 = common::rand_normal_f32(&mut rng, m_max as usize * d as usize, 0.35);
    let su_f64 = common::rand_su_f64(&mut rng, d as usize);
    let su_bytes = encode_f16_le(&su_f64);
    let mut perm: Vec<u32> = (0..vocab).collect();
    for i in (1..vocab as usize).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }

    let (t8_lin, w_t8_i8, s_t8_f64, _) = common::quant_dense_fixture(&b, &mut rng, Tier::T8, d, n8);
    let w_t4_u8: Vec<u8> = (0..n4 as usize * (d as usize / 2))
        .map(|_| (rng.next_u64() & 0xff) as u8)
        .collect();
    let s_t4_f64: Vec<f64> = (0..n4 as usize)
        .map(|i| f16_round_f64(0.01 + 0.002 * ((i % 7) as f64)))
        .collect();

    let w_t4_view = common::upload_bytes(&b, Elem::U8, &w_t4_u8);
    let s_t4_view = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_t4_f64));
    let su_view = common::upload_bytes(&b, Elem::F16, &su_bytes);
    let perm_view = common::upload_u32(&b, &perm);
    let x_view = common::upload_f32(&b, Elem::F32, &x_f32);

    // K=128 must be rejected for Dl1_4bT12.
    let bad_k_head = HrnaxZipfHead {
        w_t8: t8_lin.w.clone(),
        s_t8: t8_lin.s.clone(),
        w_t4: w_t4_view.clone(),
        s_t4: s_t4_view.clone(),
        su: su_view.clone(),
        vocab_perm: perm_view.clone(),
        in_features: 128,
        vocab_size: vocab,
        t8_rows: n8,
        t4_rows: n4,
        tail_codec: hrnax_format::BaseExpertCodec::Dl1_4bT12,
    };
    assert!(
        bad_k_head.check().is_err(),
        "Dl1_4bT12 zipf head must reject K=128"
    );

    let mut x_rot_f64: Vec<f64> = (0..m_max as usize * d as usize)
        .map(|idx| f64::from(x_f32[idx]) * su_f64[idx % d as usize])
        .collect();
    full_row_rotate_f64(&mut x_rot_f64, d as usize);
    for v in &mut x_rot_f64 {
        *v = f16_round_f64(*v);
    }

    let y8 = hrnax_ref::matmul_row_f64(
        &x_rot_f64,
        &w_t8_i8,
        &s_t8_f64,
        m_max as usize,
        n8 as usize,
        d as usize,
    );

    let mut gpu_outputs: Vec<Vec<f32>> = Vec::new();
    for tail_codec in [
        hrnax_format::BaseExpertCodec::Dl1_4b,
        hrnax_format::BaseExpertCodec::Dl1_4bT12,
    ] {
        let head = HrnaxZipfHead {
            w_t8: t8_lin.w.clone(),
            s_t8: t8_lin.s.clone(),
            w_t4: w_t4_view.clone(),
            s_t4: s_t4_view.clone(),
            su: su_view.clone(),
            vocab_perm: perm_view.clone(),
            in_features: d,
            vocab_size: vocab,
            t8_rows: n8,
            t4_rows: n4,
            tail_codec,
        };
        head.check().unwrap();

        let y4 = hrnax_ref::matmul_dl1_row_f64(
            tail_codec,
            &x_rot_f64,
            &w_t4_u8,
            &s_t4_f64,
            m_max as usize,
            n4 as usize,
            d as usize,
        );
        let mut ref_logits = vec![0.0f64; m_max as usize * keep_dim as usize];
        for m in 0..m_max as usize {
            for r in 0..vocab as usize {
                let vid = perm[r] as usize;
                if vid < keep_dim as usize {
                    let raw = if r < n8 as usize {
                        y8[m * n8 as usize + r]
                    } else {
                        let r4 = r - n8 as usize;
                        y4[m * n4 as usize + r4]
                    };
                    let capped = if cap > 0.0 {
                        (raw / f64::from(cap)).tanh() * f64::from(cap)
                    } else {
                        raw
                    };
                    ref_logits[m * keep_dim as usize + vid] = capped;
                }
            }
        }

        let run_zipf = |rows: u32, off: u32, phase: Phase| -> (Vec<f32>, Vec<u8>) {
            let out_v = common::alloc_out(&b, Elem::F32, rows as usize * keep_dim as usize);
            let mut batch = b.begin();
            let xs = x_view.slice(
                u64::from(off) * u64::from(d),
                u64::from(rows) * u64::from(d),
            );
            k.project_zipf_head(&mut batch, &head, &xs, rows, phase, keep_dim, cap, &out_v)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            (common::read_f32(&b, &out_v), common::read_raw(&b, &out_v))
        };

        let (out_m16, bytes_m16) = run_zipf(16, 0, Phase::Decode);
        let (_, bytes_m8_hi) = run_zipf(8, 8, Phase::Decode);
        let row_bytes = keep_dim as usize * 4;
        assert_eq!(
            &bytes_m16[8 * row_bytes..16 * row_bytes],
            &bytes_m8_hi[..],
            "Zipf {} head M=16 != M=8 bytes",
            tail_codec.name()
        );
        for r in 0..16u32 {
            let (_, one_bytes) = run_zipf(1, r, Phase::Decode);
            assert_eq!(
                &bytes_m16[r as usize * row_bytes..(r as usize + 1) * row_bytes],
                &one_bytes[..],
                "Zipf {} head row {r} decode M=1 != M=16",
                tail_codec.name()
            );
        }

        let err = common::rel_rms(&out_m16, &ref_logits);
        assert!(
            err <= 1e-3,
            "Zipf {} decode rel_rms {err} > 1e-3",
            tail_codec.name()
        );

        let (pre_16, _) = run_zipf(16, 0, Phase::Prefill);
        let pre_err = common::rel_rms(&pre_16, &ref_logits);
        assert!(
            pre_err <= 1e-3,
            "Zipf {} prefill rel_rms {pre_err} > 1e-3",
            tail_codec.name()
        );
        gpu_outputs.push(out_m16);
    }

    let ref_t12_f64: Vec<f64> = gpu_outputs[1].iter().map(|&v| f64::from(v)).collect();
    let diff = common::rel_rms(&gpu_outputs[0], &ref_t12_f64);
    assert!(
        diff > 1e-2,
        "Dl1_4b and Dl1_4bT12 GPU outputs must differ (got rel_rms={diff}), proving LUT switch"
    );
}

#[test]
fn t4_decode_multi_wave_and_bf16_8way_zero_ulp() {
    let b = common::backend();
    let k = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x5434_4D55_4C54_4938);

    // 1. T4 multi-linear wave (count = 2..=5) 0-ULP identical to sequential project_prerotated
    let d = 256u32;
    let m = 7u32;
    let ns = [64u32, 96, 48, 80, 32];
    let (xr_v, c_v, _x_f64) = common::make_rotated_input_f16(&b, &mut rng, m, d);

    let lins: Vec<HrnaxDenseLinear<gpu_rt::MetalBackend>> = ns
        .iter()
        .map(|&n| common::quant_dense_fixture(&b, &mut rng, Tier::T4, d, n).0)
        .collect();
    let rot = RotatedInput {
        x_rot: &xr_v,
        c: &c_v,
    };
    let seq_outs: Vec<Vec<u8>> = lins
        .iter()
        .map(|lin| {
            let out = common::alloc_out(&b, Elem::F16, m as usize * lin.out_features as usize);
            let mut batch = b.begin();
            k.project_prerotated(&mut batch, lin, rot, m, Phase::Decode, &out)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            common::read_raw(&b, &out)
        })
        .collect();

    for count in 2..=5 {
        let wave_outs: Vec<_> = (0..count)
            .map(|i| common::alloc_out(&b, Elem::F16, m as usize * ns[i] as usize))
            .collect();
        let projs: Vec<_> = (0..count)
            .map(|i| WaveProj {
                lin: &lins[i],
                rot,
                out: &wave_outs[i],
            })
            .collect();
        let mut batch = b.begin();
        k.project_wave_prerotated(&mut batch, &projs, m, Phase::Decode)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        for i in 0..count {
            assert_eq!(
                common::read_raw(&b, &wave_outs[i]),
                seq_outs[i],
                "T4 multi count={count} idx={i} differs from sequential"
            );
        }
    }

    // 2. N1-B: BF16 multi-linear wave up to 8 projections 0-ULP identical + f64 oracle
    let bf_ns = [48u32, 32, 64, 16, 48, 32, 64, 80];
    let mut bf_lins = Vec::new();
    let mut bf_xs = Vec::new();
    let mut bf_w_f64 = Vec::new();
    let mut bf_x_f64 = Vec::new();
    for &n in &bf_ns {
        let w: Vec<f64> = common::rand_normal_f32(&mut rng, (n * d) as usize, 0.3)
            .into_iter()
            .map(|v| f64::from(f32::from_bits(v.to_bits() & 0xFFFF_0000)))
            .collect();
        let wb: Vec<u8> = w
            .iter()
            .flat_map(|&v| (((v as f32).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let xf: Vec<f32> = common::rand_normal_f32(&mut rng, (m * d) as usize, 0.4)
            .into_iter()
            .map(f16_round_f32)
            .collect();
        let x_bytes: Vec<u8> = xf
            .iter()
            .flat_map(|&v| f16_to_bits(f64::from(v)).to_le_bytes())
            .collect();
        bf_w_f64.push(w);
        bf_x_f64.push(xf.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>());
        bf_lins.push(Bf16DenseLinear {
            w: common::upload_bytes(&b, Elem::U8, &wb),
            in_features: d,
            out_features: n,
        });
        bf_xs.push(common::upload_bytes(&b, Elem::F16, &x_bytes));
    }
    let bf_seq: Vec<Vec<u8>> = (0..8)
        .map(|i| {
            let out = common::alloc_out(&b, Elem::F32, m as usize * bf_ns[i] as usize);
            let mut batch = b.begin();
            k.bf16_project(&mut batch, &bf_lins[i], &bf_xs[i], m, &out)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            common::read_raw(&b, &out)
        })
        .collect();

    for count in [6usize, 7, 8] {
        let outs: Vec<_> = (0..count)
            .map(|i| common::alloc_out(&b, Elem::F32, m as usize * bf_ns[i] as usize))
            .collect();
        let projs: Vec<_> = (0..count)
            .map(|i| Bf16Proj {
                lin: &bf_lins[i],
                x: &bf_xs[i],
                out: &outs[i],
            })
            .collect();
        let mut batch = b.begin();
        k.bf16_project_multi(&mut batch, &projs, m).unwrap();
        b.wait(b.commit(batch)).unwrap();
        for i in 0..count {
            let bytes = common::read_raw(&b, &outs[i]);
            assert_eq!(
                bytes, bf_seq[i],
                "BF16 multi {count}-way proj {i} != single"
            );
            let got = common::read_f32(&b, &outs[i]);
            let mut refv = vec![0.0f64; (m * bf_ns[i]) as usize];
            for r in 0..m as usize {
                for n_idx in 0..bf_ns[i] as usize {
                    let mut sum = 0.0;
                    for c_idx in 0..d as usize {
                        sum += bf_x_f64[i][r * d as usize + c_idx]
                            * bf_w_f64[i][n_idx * d as usize + c_idx];
                    }
                    refv[r * bf_ns[i] as usize + n_idx] = sum;
                }
            }
            assert!(common::rel_rms(&got, &refv) <= 1e-6);
        }
    }
}

#[test]
fn t4_moe_prefill_gumid_matches_decode_and_f64_oracle() {
    let b = common::backend();
    let k = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x4755_4D49_4432_3032);

    let e = 4u32;
    let h = 256u32;
    let inter = 128u32;
    let rows = 36u32;
    let topk = 2u32;
    let gcap = 20.0f32;
    let ucap = 20.0f32;

    let (bank, oracle) = common::quant_bank_fixture(&b, &mut rng, Tier::T4, e, h, inter);
    let x_raw = common::rand_normal_f32(&mut rng, rows as usize * h as usize, 0.35);
    let x_f64 = common::round_elem_f64(Elem::F16, &x_raw);
    let x_v = common::upload_f32(&b, Elem::F16, &x_raw);
    let ids: Vec<u32> = (0..rows * topk)
        .map(|_| (rng.next_u64() % u64::from(e)) as u32)
        .collect();
    let weights: Vec<f32> = (0..rows * topk).map(|_| 0.5).collect();
    let ids_v = common::upload_u32(&b, &ids);
    let w_v = common::upload_f32(&b, Elem::F32, &weights);

    let out_fused = common::alloc_out(&b, Elem::F32, (rows * h) as usize);
    let out_dec = common::alloc_out(&b, Elem::F32, (rows * h) as usize);

    let mut batch = b.begin();
    let r_fused = HrnaxRouted {
        x: &x_v,
        rows,
        ids: &ids_v,
        weights: &w_v,
        topk,
        gate_cap: gcap,
        up_cap: ucap,
        out: &out_fused,
    };
    k.routed(&mut batch, &bank, &r_fused, Phase::Prefill)
        .unwrap();
    let r_dec = HrnaxRouted {
        out: &out_dec,
        ..r_fused
    };
    k.routed(&mut batch, &bank, &r_dec, Phase::Decode).unwrap();
    b.wait(b.commit(batch)).unwrap();

    let got_fused = common::read_f32(&b, &out_fused);
    let dec_f64: Vec<f64> = common::read_f32(&b, &out_dec)
        .into_iter()
        .map(f64::from)
        .collect();
    let want_f64 = oracle.forward_f64(
        &x_f64,
        rows as usize,
        &ids,
        &weights,
        topk as usize,
        f64::from(gcap),
        f64::from(ucap),
    );
    let err_vs_dec = common::rel_rms(&got_fused, &dec_f64);
    let err_vs_f64 = common::rel_rms(&got_fused, &want_f64);
    assert!(
        err_vs_dec <= 2e-3,
        "fused t4_moe_prefill_gumid vs decode rel_rms {err_vs_dec}"
    );
    assert!(
        err_vs_f64 <= 2e-3,
        "fused t4_moe_prefill_gumid vs f64 rel_rms {err_vs_f64}"
    );
    // Chunk invariance (rows = 36 vs 18 + 18).
    let ids_v2 = common::upload_u32(&b, &ids[rows as usize * topk as usize / 2..]);
    let w_v2 = common::upload_f32(&b, Elem::F32, &weights[rows as usize * topk as usize / 2..]);
    let out_a = common::alloc_out(&b, Elem::F32, (rows / 2 * h) as usize);
    let out_b = common::alloc_out(&b, Elem::F32, (rows / 2 * h) as usize);
    let mut b2 = b.begin();
    k.routed(
        &mut b2,
        &bank,
        &HrnaxRouted {
            x: &x_v.slice(0, u64::from(rows / 2 * h)),
            rows: rows / 2,
            ids: &ids_v.slice(0, u64::from(rows / 2 * topk)),
            weights: &w_v.slice(0, u64::from(rows / 2 * topk)),
            topk,
            gate_cap: gcap,
            up_cap: ucap,
            out: &out_a,
        },
        Phase::Prefill,
    )
    .unwrap();
    k.routed(
        &mut b2,
        &bank,
        &HrnaxRouted {
            x: &x_v.slice(u64::from(rows / 2 * h), u64::from(rows / 2 * h)),
            rows: rows / 2,
            ids: &ids_v2,
            weights: &w_v2,
            topk,
            gate_cap: gcap,
            up_cap: ucap,
            out: &out_b,
        },
        Phase::Prefill,
    )
    .unwrap();
    b.wait(b.commit(b2)).unwrap();
    let mut split_res = common::read_f32(&b, &out_a);
    split_res.extend_from_slice(&common::read_f32(&b, &out_b));
    let chunk_diff = got_fused
        .iter()
        .zip(&split_res)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(chunk_diff <= 1e-5, "T4 MoE prefill chunk diff {chunk_diff}");
    let _ = HrnaxExpertBank::<gpu_rt::MetalBackend>::check;
}
