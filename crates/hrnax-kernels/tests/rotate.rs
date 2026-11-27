//! Metal GPU parity and 0-ULP row-invariance tests for `rms_hfull`, `hfull_only`,
//! and `mid_softcap_hfull` against `hrnax_ref` CPU `f64` oracle.

mod common;

use gpu_rt::{Backend, Elem};
use hrnax_kernels::HfullGroup;
use hrnax_ref::{
    SplitMix64, encode_f16_le, full_row_rotate_f64, rms_hfull_f64, row_mid_riser_scalar_f64,
};

#[test]
fn rms_hfull_parity_and_zero_ulp_invariance() {
    let b = common::backend();
    let k_runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x524D_5348);
    let eps = 1e-6f32;

    for &k in &[128u32, 1152, 2304, 3072] {
        for &in_elem in &[Elem::BF16, Elem::F16, Elem::F32] {
            let ku = k as usize;
            let x_raw = common::rand_normal_f32(&mut rng, 64 * ku, 1.2);
            let w_raw: Vec<f32> = (0..ku)
                .map(|_| 0.8 + 0.4 * (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32)
                .collect();
            let su_f64 = common::rand_su_f64(&mut rng, ku);

            let x_f64 = common::round_elem_f64(in_elem, &x_raw);
            let w_f64 = common::round_elem_f64(in_elem, &w_raw);
            let (want_y, want_c) = rms_hfull_f64(&x_f64, &w_f64, &su_f64, 64, ku, f64::from(eps));

            let x_dev = common::upload_f32(&b, in_elem, &x_raw);
            let w_dev = common::upload_f32(&b, in_elem, &w_raw);
            let su_dev = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&su_f64));

            let mut row0_y_bytes: Option<Vec<u8>> = None;
            let mut row0_c_bytes: Option<Vec<u8>> = None;

            for &rows in &[1u32, 8, 16, 64] {
                let x_slice = x_dev.slice(0, u64::from(rows) * u64::from(k));
                let y_out = common::alloc_out(&b, Elem::F16, rows as usize * ku);
                let c_out = common::alloc_out(&b, Elem::F32, rows as usize);

                let mut batch = b.begin();
                k_runner
                    .rms_hfull(
                        &mut batch, &x_slice, &w_dev, &su_dev, eps, rows, k, &y_out, &c_out,
                    )
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();

                let got_y = common::read_f32(&b, &y_out);
                let got_c = common::read_f32(&b, &c_out);
                let err_y = common::rel_rms(&got_y, &want_y[..rows as usize * ku]);
                let err_c = common::rel_rms(&got_c, &want_c[..rows as usize]);
                assert!(
                    err_y < 1e-3,
                    "rms_hfull K={k} InT={in_elem:?} M={rows}: y rel_rms={err_y:.3e}"
                );
                assert!(
                    err_c < 1e-4,
                    "rms_hfull K={k} InT={in_elem:?} M={rows}: c rel_rms={err_c:.3e}"
                );

                // Strict 0-ULP byte-identical row 0 across M = 1, 8, 16!
                let y_raw = common::read_raw(&b, &y_out);
                let c_raw = common::read_raw(&b, &c_out);
                let r0_y = y_raw[..ku * 2].to_vec();
                let r0_c = c_raw[..4].to_vec();
                if let Some(ref base) = row0_y_bytes {
                    assert_eq!(
                        &r0_y, base,
                        "rms_hfull 0-ULP y row-0 mismatch K={k} InT={in_elem:?} M={rows}"
                    );
                } else {
                    row0_y_bytes = Some(r0_y);
                }
                if let Some(ref base) = row0_c_bytes {
                    assert_eq!(
                        &r0_c, base,
                        "rms_hfull 0-ULP c row-0 mismatch K={k} InT={in_elem:?} M={rows}"
                    );
                } else {
                    row0_c_bytes = Some(r0_c);
                }
            }
        }
    }
}

#[test]
fn hfull_only_parity_and_zero_ulp_invariance() {
    let b = common::backend();
    let k_runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x4846_554C);

    for &k in &[128u32, 1152, 2304, 3072] {
        for &in_elem in &[Elem::BF16, Elem::F16, Elem::F32] {
            let ku = k as usize;
            let x_raw = common::rand_normal_f32(&mut rng, 16 * ku, 1.0);
            let su_f64 = common::rand_su_f64(&mut rng, ku);

            let x_f64 = common::round_elem_f64(in_elem, &x_raw);
            let mut want_y = vec![0.0f64; 16 * ku];
            for r in 0..16 {
                for j in 0..ku {
                    want_y[r * ku + j] = x_f64[r * ku + j] * su_f64[j];
                }
            }
            full_row_rotate_f64(&mut want_y, ku);
            let want_c = row_mid_riser_scalar_f64(&want_y, 16, ku);

            let x_dev = common::upload_f32(&b, in_elem, &x_raw);
            let su_dev = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&su_f64));

            let mut row0_y_bytes: Option<Vec<u8>> = None;
            let mut row0_c_bytes: Option<Vec<u8>> = None;

            for &rows in &[1u32, 8, 16] {
                let x_slice = x_dev.slice(0, u64::from(rows) * u64::from(k));
                let y_out = common::alloc_out(&b, Elem::F16, rows as usize * ku);
                let c_out = common::alloc_out(&b, Elem::F32, rows as usize);

                let mut batch = b.begin();
                k_runner
                    .hfull_only(&mut batch, &x_slice, &su_dev, rows, k, &y_out, &c_out)
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();

                let got_y = common::read_f32(&b, &y_out);
                let got_c = common::read_f32(&b, &c_out);
                let err_y = common::rel_rms(&got_y, &want_y[..rows as usize * ku]);
                let err_c = common::rel_rms(&got_c, &want_c[..rows as usize]);
                assert!(
                    err_y < 1e-3,
                    "hfull_only K={k} InT={in_elem:?} M={rows}: y rel_rms={err_y:.3e}"
                );
                assert!(
                    err_c < 1e-4,
                    "hfull_only K={k} InT={in_elem:?} M={rows}: c rel_rms={err_c:.3e}"
                );

                let y_raw = common::read_raw(&b, &y_out);
                let c_raw = common::read_raw(&b, &c_out);
                if let Some(ref base) = row0_y_bytes {
                    assert_eq!(&y_raw[..ku * 2], base.as_slice());
                } else {
                    row0_y_bytes = Some(y_raw[..ku * 2].to_vec());
                }
                if let Some(ref base) = row0_c_bytes {
                    assert_eq!(&c_raw[..4], base.as_slice());
                } else {
                    row0_c_bytes = Some(c_raw[..4].to_vec());
                }
            }
        }
    }
}

#[test]
fn mid_softcap_hfull_parity_capped_and_uncapped_and_zero_ulp() {
    let b = common::backend();
    let k_runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x4D49_4448);
    let experts = 8usize;

    for &inter in &[128u32, 1152] {
        let iu = inter as usize;
        let max_slots = 32usize;
        let gu_raw = common::rand_normal_f32(&mut rng, max_slots * 2 * iu, 2.5);
        let slot_experts: Vec<u32> = (0..max_slots)
            .map(|s| (s * 3 + 1) as u32 % experts as u32)
            .collect();
        let down_su = common::rand_su_f64(&mut rng, experts * iu);

        let gu_dev = common::upload_f32(&b, Elem::F32, &gu_raw);
        let exp_dev = common::upload_u32(&b, &slot_experts);
        let su_dev = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&down_su));

        for &(gate_cap, up_cap) in &[(4.0f32, 25.0f32), (0.0f32, 0.0f32)] {
            // CPU f64 oracle
            let mut want_y = vec![0.0f64; max_slots * iu];
            for s in 0..max_slots {
                let e = slot_experts[s] as usize;
                for j in 0..iu {
                    let g = f64::from(gu_raw[s * 2 * iu + 2 * j]);
                    let u = f64::from(gu_raw[s * 2 * iu + 2 * j + 1]);
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let gc = if gate_cap > 0.0 {
                        (g / f64::from(gate_cap)).tanh() * f64::from(gate_cap)
                    } else {
                        g
                    };
                    let uc = if up_cap > 0.0 {
                        (u / f64::from(up_cap)).tanh() * f64::from(up_cap)
                    } else {
                        u
                    };
                    want_y[s * iu + j] = gc * sig * uc * down_su[e * iu + j];
                }
            }
            full_row_rotate_f64(&mut want_y, iu);
            let want_c = row_mid_riser_scalar_f64(&want_y, max_slots, iu);

            let mut slot0_y_bytes: Option<Vec<u8>> = None;
            let mut slot0_c_bytes: Option<Vec<u8>> = None;

            for &slots in &[1u32, 8, 32] {
                let gu_s = gu_dev.slice(0, u64::from(slots) * 2 * u64::from(inter));
                let exp_s = exp_dev.slice(0, u64::from(slots));
                let y_out = common::alloc_out(&b, Elem::F16, slots as usize * iu);
                let c_out = common::alloc_out(&b, Elem::F32, slots as usize);

                let mut batch = b.begin();
                k_runner
                    .mid_softcap_hfull(
                        &mut batch, &gu_s, &exp_s, &su_dev, slots, inter, gate_cap, up_cap, &y_out,
                        &c_out,
                    )
                    .unwrap();
                b.wait(b.commit(batch)).unwrap();

                let got_y = common::read_f32(&b, &y_out);
                let got_c = common::read_f32(&b, &c_out);
                let err_y = common::rel_rms(&got_y, &want_y[..slots as usize * iu]);
                let err_c = common::rel_rms(&got_c, &want_c[..slots as usize]);
                assert!(
                    err_y < 1e-3,
                    "mid_softcap_hfull inter={inter} caps=({gate_cap},{up_cap}) slots={slots}: y rel_rms={err_y:.3e}"
                );
                assert!(
                    err_c < 1e-4,
                    "mid_softcap_hfull inter={inter} caps=({gate_cap},{up_cap}) slots={slots}: c rel_rms={err_c:.3e}"
                );

                let y_raw = common::read_raw(&b, &y_out);
                let c_raw = common::read_raw(&b, &c_out);
                if let Some(ref base) = slot0_y_bytes {
                    assert_eq!(&y_raw[..iu * 2], base.as_slice());
                } else {
                    slot0_y_bytes = Some(y_raw[..iu * 2].to_vec());
                }
                if let Some(ref base) = slot0_c_bytes {
                    assert_eq!(&c_raw[..4], base.as_slice());
                } else {
                    slot0_c_bytes = Some(c_raw[..4].to_vec());
                }
            }
        }
    }
}

#[test]
fn hfull_only_batch_zero_ulp_matches_sequential() {
    let b = common::backend();
    let k_runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xBA7C_4846);

    for &k in &[128u32, 1152, 2304] {
        for &in_elem in &[Elem::F32, Elem::BF16, Elem::F16] {
            let ku = k as usize;
            let xs: Vec<_> = (0..4)
                .map(|_| {
                    let raw = common::rand_normal_f32(&mut rng, 16 * ku, 1.0);
                    common::upload_f32(&b, in_elem, &raw)
                })
                .collect();
            let sus: Vec<_> = (0..4)
                .map(|_| {
                    let su = common::rand_su_f64(&mut rng, ku);
                    common::upload_bytes(&b, Elem::F16, &encode_f16_le(&su))
                })
                .collect();

            for g_cnt in 1..=4usize {
                for &rows in &[1u32, 2, 4, 7, 8, 16] {
                    let x_slices: Vec<_> = (0..g_cnt)
                        .map(|i| xs[i].slice(0, u64::from(rows) * u64::from(k)))
                        .collect();
                    let y_batch: Vec<_> = (0..g_cnt)
                        .map(|_| common::alloc_out(&b, Elem::F16, rows as usize * ku))
                        .collect();
                    let c_batch: Vec<_> = (0..g_cnt)
                        .map(|_| common::alloc_out(&b, Elem::F32, rows as usize))
                        .collect();
                    let y_seq: Vec<_> = (0..g_cnt)
                        .map(|_| common::alloc_out(&b, Elem::F16, rows as usize * ku))
                        .collect();
                    let c_seq: Vec<_> = (0..g_cnt)
                        .map(|_| common::alloc_out(&b, Elem::F32, rows as usize))
                        .collect();

                    let _ = k_runner.take_launches();
                    let mut batch = b.begin();
                    let groups: Vec<_> = (0..g_cnt)
                        .map(|i| HfullGroup {
                            x: &x_slices[i],
                            su_inv: &sus[i],
                            x_rot_out: &y_batch[i],
                            c_out: &c_batch[i],
                        })
                        .collect();
                    k_runner
                        .hfull_only_batch(&mut batch, &groups, rows, k)
                        .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                    let launches = k_runner.take_launches();
                    match g_cnt {
                        1 => {
                            assert_eq!(launches.get("hrnax_hfull_only").copied().unwrap_or(0), 1);
                            assert_eq!(
                                launches.get("hrnax_hfull_only_multi").copied().unwrap_or(0),
                                0
                            );
                        }
                        2 | 3 => {
                            assert_eq!(
                                launches.get("hrnax_hfull_only_multi").copied().unwrap_or(0),
                                1,
                                "g_cnt={g_cnt} K={k} InT={in_elem:?}: expected 1 multi launch, got {launches:?}"
                            );
                            assert_eq!(launches.get("hrnax_hfull_only").copied().unwrap_or(0), 0);
                        }
                        4 => {
                            assert_eq!(
                                launches.get("hrnax_hfull_only_multi").copied().unwrap_or(0),
                                1
                            );
                            assert_eq!(launches.get("hrnax_hfull_only").copied().unwrap_or(0), 1);
                        }
                        _ => unreachable!(),
                    }

                    let mut batch = b.begin();
                    for i in 0..g_cnt {
                        k_runner
                            .hfull_only(
                                &mut batch,
                                &x_slices[i],
                                &sus[i],
                                rows,
                                k,
                                &y_seq[i],
                                &c_seq[i],
                            )
                            .unwrap();
                    }
                    b.wait(b.commit(batch)).unwrap();

                    for i in 0..g_cnt {
                        assert_eq!(
                            common::read_raw(&b, &y_batch[i]),
                            common::read_raw(&b, &y_seq[i]),
                            "hfull_only_batch y 0-ULP mismatch: g={g_cnt} i={i} K={k} InT={in_elem:?} M={rows}"
                        );
                        assert_eq!(
                            common::read_raw(&b, &c_batch[i]),
                            common::read_raw(&b, &c_seq[i]),
                            "hfull_only_batch c 0-ULP mismatch: g={g_cnt} i={i} K={k} InT={in_elem:?} M={rows}"
                        );
                    }
                }
            }
        }
    }
}
