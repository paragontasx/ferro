//! Metal GPU parity and strict 0-ULP decode row-invariance tests for dense `T8` and `T4`
//! projections (both `Phase::Decode` and `Phase::Prefill`, `HwClass::Nax` and forced
//! `HwClass::Simd`, `OutT ∈ {F32, BF16, F16}`, Inkling 2 shapes and non-multiple-of-64 `N`).

mod common;

use gpu_rt::{Backend, Elem};
use hrnax_format::Tier;
use hrnax_kernels::{HwClass, KernelError, Phase, RotatedInput, WaveProj};
use hrnax_ref::{SplitMix64, f16_round_f64, full_row_rotate_f64, matmul_row_f64};

fn check_dense_matrix(
    tier: Tier,
    force_class: Option<HwClass>,
    k: u32,
    n: u32,
    ms: &[u32],
    outs: &[Elem],
) {
    let b = common::backend();
    let runner = common::kernels(&b, force_class);
    let mut rng = SplitMix64::new(0xDE45_0001 ^ (u64::from(k) << 16) ^ u64::from(n));

    let (lin, q, s_f64, _su_f64) = common::quant_dense_fixture(&b, &mut rng, tier, k, n);
    let max_m = *ms.iter().max().unwrap();
    let (x_rot_all, c_all, x_f64_all) = common::make_rotated_input_f16(&b, &mut rng, max_m, k);
    let want_all = matmul_row_f64(
        &x_f64_all,
        &q,
        &s_f64,
        max_m as usize,
        n as usize,
        k as usize,
    );

    let f32_bar: f64 = match tier {
        Tier::T8 => 5e-4,
        Tier::T4 => 1e-3,
    };

    for &out_elem in outs {
        for &phase in &[Phase::Decode, Phase::Prefill] {
            for &m in ms {
                let x_rot = x_rot_all.slice(0, u64::from(m) * u64::from(k));
                let c = c_all.slice(0, u64::from(m));
                let y = common::alloc_out(&b, out_elem, m as usize * n as usize);

                let mut batch = b.begin();
                runner
                    .project_prerotated(
                        &mut batch,
                        &lin,
                        RotatedInput {
                            x_rot: &x_rot,
                            c: &c,
                        },
                        m,
                        phase,
                        &y,
                    )
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();

                let got = common::read_f32(&b, &y);
                let want = &want_all[..m as usize * n as usize];
                let err = common::rel_rms(&got, want);
                let bar = match out_elem {
                    Elem::F32 => f32_bar,
                    Elem::F16 => f32_bar.max(1e-3),
                    Elem::BF16 => 5e-3,
                    _ => unreachable!(),
                };
                assert!(
                    err < bar,
                    "dense tier={tier} hw={:?} phase={phase:?} {k}->{n} M={m} out={out_elem:?}: rel_rms={err:.3e} >= {bar:.3e}",
                    runner.hw_class()
                );
            }
        }
    }
}

#[test]
fn dense_t8_and_t4_inkling_shapes_nax_and_simd() {
    // Inkling 2 Mini attention & MLP dimensions + non-multiple-of-64/16 N (`96`, `100`) across M = 1, 7, 8, 16, 65, 130.
    for &tier in &[Tier::T8, Tier::T4] {
        for &(k, n) in &[
            (2304u32, 384u32),
            (2304, 1024),
            (2304, 3072),
            (3072, 2304),
            (256, 96),
            (128, 100),
        ] {
            check_dense_matrix(
                tier,
                None,
                k,
                n,
                &[1, 7, 8, 16, 17, 31, 32, 33, 65, 130],
                &[Elem::F32, Elem::BF16, Elem::F16],
            );
        }
        // Forced HwClass::Simd fallback for both Decode and Prefill.
        check_dense_matrix(
            tier,
            Some(HwClass::Simd),
            2304,
            384,
            &[1, 7, 16, 65],
            &[Elem::F32, Elem::BF16],
        );
    }
}

#[test]
fn dense_project_standalone_matches_oracle() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x5052_4F4A);

    for &tier in &[Tier::T8, Tier::T4] {
        let (k, n, m) = (1152u32, 256u32, 9u32);
        let (lin, q, s_f64, su_f64) = common::quant_dense_fixture(&b, &mut rng, tier, k, n);
        let x_raw = common::rand_normal_f32(&mut rng, m as usize * k as usize, 0.8);
        let x_bf16_f64 = common::round_elem_f64(Elem::BF16, &x_raw);

        let mut x_rot_f64 = vec![0.0f64; m as usize * k as usize];
        for r in 0..m as usize {
            for j in 0..k as usize {
                x_rot_f64[r * k as usize + j] = x_bf16_f64[r * k as usize + j] * su_f64[j];
            }
        }
        full_row_rotate_f64(&mut x_rot_f64, k as usize);
        for v in &mut x_rot_f64 {
            *v = f16_round_f64(*v);
        }
        let want = matmul_row_f64(&x_rot_f64, &q, &s_f64, m as usize, n as usize, k as usize);

        let x_dev = common::upload_f32(&b, Elem::BF16, &x_raw);
        for &phase in &[Phase::Decode, Phase::Prefill] {
            let y = common::alloc_out(&b, Elem::F32, m as usize * n as usize);
            let mut batch = b.begin();
            runner
                .project(&mut batch, &lin, &x_dev, m, phase, &y)
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let got = common::read_f32(&b, &y);
            let err = common::rel_rms(&got, &want);
            assert!(
                err < 1.2e-3,
                "standalone project tier={tier} phase={phase:?}: rel_rms={err:.3e}"
            );
        }
    }
}

#[test]
fn dense_t8_and_t4_decode_strict_zero_ulp_row_invariance() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x0000_0050_D1CE);

    for &tier in &[Tier::T8, Tier::T4] {
        // Test both even-256 K (2304) and odd-128 tail K (1152).
        for &(k, n) in &[(2304u32, 384u32), (1152, 256)] {
            let (lin, _q, _s, _su) = common::quant_dense_fixture(&b, &mut rng, tier, k, n);
            let (x_rot_all, c_all, _) = common::make_rotated_input_f16(&b, &mut rng, 16, k);

            for &out_elem in &[Elem::F32, Elem::BF16, Elem::F16] {
                let row_bytes = n as usize * out_elem.size();
                let mut ref_row0: Option<Vec<u8>> = None;

                for &m in &[1u32, 2, 4, 7, 8, 16] {
                    let x_rot = x_rot_all.slice(0, u64::from(m) * u64::from(k));
                    let c = c_all.slice(0, u64::from(m));
                    let y = common::alloc_out(&b, out_elem, m as usize * n as usize);

                    let mut batch = b.begin();
                    runner
                        .project_prerotated(
                            &mut batch,
                            &lin,
                            RotatedInput {
                                x_rot: &x_rot,
                                c: &c,
                            },
                            m,
                            Phase::Decode,
                            &y,
                        )
                        .unwrap();
                    b.wait(b.commit(batch)).unwrap();

                    let raw = common::read_raw(&b, &y);
                    let row0 = raw[..row_bytes].to_vec();
                    if let Some(ref base) = ref_row0 {
                        assert_eq!(
                            &row0, base,
                            "0-ULP violation: tier={tier} {k}->{n} out={out_elem:?} M={m} != M=1"
                        );
                    } else {
                        ref_row0 = Some(row0);
                    }
                }
            }
        }
    }
}

#[test]
fn dense_warm_and_validation_refusals() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xBAAD_F00D);
    let (mut lin, _, _, _) = common::quant_dense_fixture(&b, &mut rng, Tier::T8, 256, 128);

    // Warm populates pipeline cache cleanly.
    runner
        .warm_dense(&lin, Phase::Decode, &[1, 8], Elem::BF16)
        .unwrap();
    runner
        .warm_dense(&lin, Phase::Prefill, &[64], Elem::F32)
        .unwrap();
    assert!(runner.compiled_pipelines() >= 3);
    let launches = runner.take_launches();
    assert!(!launches.is_empty());

    // Unaligned K refused.
    lin.in_features = 192;
    assert!(matches!(
        lin.check(),
        Err(KernelError::NotMultipleOf128 { .. })
    ));
    lin.in_features = 256;

    // Zero rows refused.
    let x = common::alloc_out(&b, Elem::BF16, 256);
    let y = common::alloc_out(&b, Elem::F32, 128);
    let mut batch = b.begin();
    assert!(matches!(
        runner.project(&mut batch, &lin, &x, 0, Phase::Decode, &y),
        Err(KernelError::NoRows)
    ));
}

#[test]
fn t8_decode_multi_zero_ulp_shared_and_multi_input() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xFA57_0005);

    let k = 256u32;
    // Include non-multiple-of-16 N (`100`) alongside aligned Inkling-style ratios.
    let ns = [384u32, 100, 256, 128, 144];
    let lins: Vec<_> = ns
        .iter()
        .map(|&n| common::quant_dense_fixture(&b, &mut rng, Tier::T8, k, n).0)
        .collect();
    let (x0_all, c0_all, _) = common::make_rotated_input_f16(&b, &mut rng, 16, k);
    let (x1_all, c1_all, _) = common::make_rotated_input_f16(&b, &mut rng, 16, k);
    let (x2_all, c2_all, _) = common::make_rotated_input_f16(&b, &mut rng, 16, k);

    for count in 2..=5usize {
        for shared_input in [true, false] {
            for &out_elem in &[Elem::F32, Elem::BF16, Elem::F16] {
                let mut ref_row0: Vec<Option<Vec<u8>>> = vec![None; count];
                for &m in &[1u32, 2, 4, 7, 8, 16] {
                    let x0 = x0_all.slice(0, u64::from(m) * u64::from(k));
                    let c0 = c0_all.slice(0, u64::from(m));
                    let x1 = x1_all.slice(0, u64::from(m) * u64::from(k));
                    let c1 = c1_all.slice(0, u64::from(m));
                    let x2 = x2_all.slice(0, u64::from(m) * u64::from(k));
                    let c2 = c2_all.slice(0, u64::from(m));
                    let rots = [
                        RotatedInput { x_rot: &x0, c: &c0 },
                        RotatedInput { x_rot: &x1, c: &c1 },
                        RotatedInput { x_rot: &x2, c: &c2 },
                    ];
                    let rot_idx = |i: usize| -> usize {
                        if shared_input {
                            0
                        } else {
                            match i {
                                0..=2 => 0,
                                3 => 1,
                                _ => 2,
                            }
                        }
                    };

                    let outs_fused: Vec<_> = (0..count)
                        .map(|i| common::alloc_out(&b, out_elem, m as usize * ns[i] as usize))
                        .collect();
                    let outs_seq: Vec<_> = (0..count)
                        .map(|i| common::alloc_out(&b, out_elem, m as usize * ns[i] as usize))
                        .collect();

                    let _ = runner.take_launches();
                    let mut batch = b.begin();
                    let projs: Vec<_> = (0..count)
                        .map(|i| WaveProj {
                            lin: &lins[i],
                            rot: rots[rot_idx(i)],
                            out: &outs_fused[i],
                        })
                        .collect();
                    runner
                        .project_wave_prerotated(&mut batch, &projs, m, Phase::Decode)
                        .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    let launches = runner.take_launches();
                    assert_eq!(
                        launches.get("hrnax_t8_decode_multi").copied().unwrap_or(0),
                        1,
                        "count={count} shared={shared_input} M={m}: expected 1 fused launch, got {launches:?}"
                    );
                    assert_eq!(launches.get("hrnax_t8_decode_row").copied().unwrap_or(0), 0);

                    let mut batch = b.begin();
                    for i in 0..count {
                        runner
                            .project_prerotated(
                                &mut batch,
                                &lins[i],
                                rots[rot_idx(i)],
                                m,
                                Phase::Decode,
                                &outs_seq[i],
                            )
                            .unwrap();
                    }
                    b.wait(b.commit(batch)).unwrap();

                    for i in 0..count {
                        let fused_raw = common::read_raw(&b, &outs_fused[i]);
                        let seq_raw = common::read_raw(&b, &outs_seq[i]);
                        assert_eq!(
                            fused_raw, seq_raw,
                            "0-ULP mismatch: count={count} shared={shared_input} out={out_elem:?} M={m} proj={i}"
                        );
                        let row_bytes = ns[i] as usize * out_elem.size();
                        let row0 = fused_raw[..row_bytes].to_vec();
                        if let Some(ref base) = ref_row0[i] {
                            assert_eq!(
                                &row0, base,
                                "0-ULP row-0 invariance violation: count={count} shared={shared_input} out={out_elem:?} M={m} proj={i}"
                            );
                        } else {
                            ref_row0[i] = Some(row0);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn t8_project_prerotated_softcap_zero_ulp_and_row_invariant() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x50F7_CA90);

    let (k, n, keep, cap) = (256u32, 320u32, 293u32, 30.0f32);
    let (lin, _q, _s, _su) = common::quant_dense_fixture(&b, &mut rng, Tier::T8, k, n);
    let (x_rot_all, c_all, _) = common::make_rotated_input_f16(&b, &mut rng, 16, k);

    let mut ref_row0: Option<Vec<u8>> = None;
    for &m in &[1u32, 2, 4, 7, 8, 16] {
        let xr = x_rot_all.slice(0, u64::from(m) * u64::from(k));
        let c = c_all.slice(0, u64::from(m));
        let y_fused = common::alloc_out(&b, Elem::F32, m as usize * keep as usize);
        let y_raw = common::alloc_out(&b, Elem::F32, m as usize * n as usize);

        let mut batch = b.begin();
        runner
            .project_prerotated_softcap(
                &mut batch,
                &lin,
                RotatedInput { x_rot: &xr, c: &c },
                m,
                keep,
                cap,
                &y_fused,
            )
            .unwrap();
        runner
            .project_prerotated(
                &mut batch,
                &lin,
                RotatedInput { x_rot: &xr, c: &c },
                m,
                Phase::Decode,
                &y_raw,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let fused_raw = common::read_raw(&b, &y_fused);
        let row0 = fused_raw[..keep as usize * 4].to_vec();
        if let Some(ref base) = ref_row0 {
            assert_eq!(
                &row0, base,
                "softcap row-0 0-ULP invariance failed at M={m} != M=1"
            );
        } else {
            ref_row0 = Some(row0);
        }

        let got = common::read_f32(&b, &y_fused);
        let raw = common::read_f32(&b, &y_raw);
        let mut max_err = 0.0f32;
        for r in 0..m as usize {
            for j in 0..keep as usize {
                let want = (raw[r * n as usize + j] / cap).tanh() * cap;
                max_err = max_err.max((got[r * keep as usize + j] - want).abs());
            }
        }
        assert!(
            max_err <= 2e-5,
            "softcap parity mismatch at M={m}: max_err={max_err:.3e}"
        );
    }
}

#[test]
fn dense_t8_softcap_and_wave_m17_to_m64_nax_parity() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x1732_4864);

    let (k, n, keep, cap) = (256u32, 320u32, 293u32, 30.0f32);
    let (lin, q, s_f64, _) = common::quant_dense_fixture(&b, &mut rng, Tier::T8, k, n);
    let (x_rot_all, c_all, x_f64_all) = common::make_rotated_input_f16(&b, &mut rng, 64, k);
    let want_raw_all = matmul_row_f64(&x_f64_all, &q, &s_f64, 64, n as usize, k as usize);

    for &m in &[17u32, 32, 48, 64] {
        let xr = x_rot_all.slice(0, u64::from(m) * u64::from(k));
        let c = c_all.slice(0, u64::from(m));
        let y_sc = common::alloc_out(&b, Elem::F32, m as usize * keep as usize);
        let y_pre = common::alloc_out(&b, Elem::F32, m as usize * n as usize);

        let mut batch = b.begin();
        runner
            .project_prerotated_softcap(
                &mut batch,
                &lin,
                RotatedInput { x_rot: &xr, c: &c },
                m,
                keep,
                cap,
                &y_sc,
            )
            .unwrap();
        runner
            .project_prerotated(
                &mut batch,
                &lin,
                RotatedInput { x_rot: &xr, c: &c },
                m,
                Phase::Prefill,
                &y_pre,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let got = common::read_f32(&b, &y_sc);
        let pre = common::read_f32(&b, &y_pre);
        let mut max_vs_pre = 0.0f32;
        let mut want_sc = Vec::with_capacity(m as usize * keep as usize);
        for r in 0..m as usize {
            for j in 0..keep as usize {
                let v = want_raw_all[r * n as usize + j];
                want_sc.push((v / f64::from(cap)).tanh() * f64::from(cap));
                let pre_sc = (pre[r * n as usize + j] / cap).tanh() * cap;
                max_vs_pre = max_vs_pre.max((got[r * keep as usize + j] - pre_sc).abs());
            }
        }
        assert!(
            max_vs_pre <= 1e-5,
            "T8 softcap M={m} vs NAX prefill+tanh max_diff={max_vs_pre:.3e}"
        );
        let err = common::rel_rms(&got, &want_sc);
        assert!(err <= 1e-5, "T8 softcap M={m} vs f64 rel_rms={err:.3e}");
    }

    // Wave projections (T4 & T8) at M=17, 32, 48, 64 match sequential M=1 <= 1e-5.
    for &tier in &[Tier::T4, Tier::T8] {
        let lins: Vec<_> = [128u32, 256, 192]
            .iter()
            .map(|&nn| common::quant_dense_fixture(&b, &mut rng, tier, k, nn).0)
            .collect();
        for &m in &[17u32, 32, 48, 64] {
            let xr = x_rot_all.slice(0, u64::from(m) * u64::from(k));
            let c = c_all.slice(0, u64::from(m));
            let rot = RotatedInput { x_rot: &xr, c: &c };
            let outs: Vec<_> = lins
                .iter()
                .map(|l| common::alloc_out(&b, Elem::F32, m as usize * l.out_features as usize))
                .collect();
            let seqs: Vec<_> = lins
                .iter()
                .map(|l| common::alloc_out(&b, Elem::F32, m as usize * l.out_features as usize))
                .collect();
            let projs: Vec<_> = lins
                .iter()
                .zip(outs.iter())
                .map(|(lin, out)| WaveProj { lin, rot, out })
                .collect();
            let mut batch = b.begin();
            runner
                .project_wave_prerotated(&mut batch, &projs, m, Phase::Decode)
                .unwrap();
            for (lin, seq) in lins.iter().zip(&seqs) {
                runner
                    .project_prerotated(&mut batch, lin, rot, m, Phase::Prefill, seq)
                    .unwrap();
            }
            b.wait(b.commit(batch)).unwrap();
            for (o, s) in outs.iter().zip(&seqs) {
                assert_eq!(common::read_raw(&b, o), common::read_raw(&b, s));
            }
        }
    }
}
