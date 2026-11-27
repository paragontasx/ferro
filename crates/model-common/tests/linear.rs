//! Tests of `Linear`, `Uploader`, `WeightSource`, shared `su` deduplication, and fused `apply_wave`.

#![cfg(target_os = "macos")]
#![allow(clippy::needless_range_loop)]

mod common;

use std::sync::Arc;

use common::*;
use gpu_rt::{Backend, Elem, ScratchPool};
use hrnax_format::Tier;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxOpts, Phase};
use model_common::{Linear, ModelError, PLAIN, Uploader, WeightSource};
use safetensors_mmap::Dtype;

#[test]
fn storage_dtype_is_kept() {
    let b = backend();
    let up = Uploader::new(Arc::clone(&b));
    let mut src = MemSource::default();
    let vals: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.013).collect();
    for d in [Dtype::F16, Dtype::BF16, Dtype::F32] {
        src.put_plain(&format!("w.{}", d.name()), d, &[2, 128], &vals);
    }
    src.put_plain("a", Dtype::BF16, &[3], &[1.0, 2.0, 3.0]);
    for (d, e) in [
        (Dtype::F16, Elem::F16),
        (Dtype::BF16, Elem::BF16),
        (Dtype::F32, Elem::F32),
    ] {
        let name = format!("w.{}", d.name());
        let v = up.plain(&src, &name, PLAIN, &[2, 128]).unwrap();
        assert_eq!(v.elem, e);
        assert_eq!(read_bytes(&b, &v), src.plain(&name).unwrap().bytes);
    }
    // A slot refuses a type it does not take, and a wrong shape, by name.
    assert!(matches!(
        up.plain(&src, "a", &[Dtype::F32], &[3]),
        Err(ModelError::WeightType { .. })
    ));
    assert!(matches!(
        up.plain(&src, "a", &[Dtype::BF16], &[4]),
        Err(ModelError::WeightShape { .. })
    ));
    // `host_f32` reads the stored values exactly.
    let h = Uploader::<B>::host_f32(&src, "w.BF16", PLAIN, &[2, 128]).unwrap();
    let want: Vec<f32> = vals.iter().map(|&v| as_elem(Elem::BF16, v)).collect();
    assert_eq!(h, want);
}

#[test]
fn plain_linear_resolves_and_matches_matmul() {
    let b = backend();
    let c = cx();
    let up = Uploader::new(Arc::clone(&b));
    let mut src = MemSource::default();
    let wp = inputs(9, 384, 256, Elem::F16, 0.05);
    src.put_plain("p.weight", Dtype::F16, &[384, 256], &wp);
    let lp = Linear::load(&src, &up, "p", 256, 384).unwrap();
    assert!(!lp.is_hrnax());
    assert!(
        matches!(Linear::<B>::load(&src, &up, "nothing", 256, 384), Err(ModelError::MissingWeight(n)) if n == "nothing")
    );
    assert!(matches!(
        Linear::<B>::load(&src, &up, "p", 384, 256),
        Err(ModelError::WeightShape { .. })
    ));
    let rows = 5;
    let x = inputs(3, rows, 256, Elem::BF16, 1.0);
    let xv = upload_f32_as(&b, Elem::BF16, &x);
    let (truth, _) = ops::cpu::matmul_f64(&wp, 1, 384, 256, &x, rows);
    for phase in [Phase::Decode, Phase::Prefill] {
        let yp = zeros(&b, Elem::F32, rows * 384);
        run(&b, |batch| {
            lp.apply(&c, batch, &xv, rows as u32, phase, &yp).unwrap();
        });
        let got = read_f32(&b, &yp);
        for (i, (&g, &t)) in got.iter().zip(&truth).enumerate() {
            assert!(
                (f64::from(g) - t).abs() <= 1e-4,
                "plain {phase:?} at {i}: got {g} want {t}"
            );
        }
    }
}

#[test]
fn hrnax_shared_su_dedup_and_apply_wave_rotation_reuse() {
    let k = 256u32;
    let su_vals: Vec<f64> = (0..k as usize)
        .map(|i| if i % 2 == 0 { 1.1 } else { -0.9 })
        .collect();
    let su_bytes = hrnax_ref::encode_f16_le(&su_vals);
    let mut mem = MemSource::default();
    let specs = [
        ("q", 256u32, Tier::T8),
        ("r", 128u32, Tier::T8),
        ("g", 256u32, Tier::T8),
        ("k", 128u32, Tier::T8),
        ("v", 128u32, Tier::T4),
    ];
    for (idx, &(name, outf, tier)) in specs.iter().enumerate() {
        let w_len = outf as usize * tier.row_bytes(k) as usize;
        let w: Vec<u8> = (0..w_len)
            .map(|j| ((j.wrapping_mul(37 + idx * 13)) ^ (j >> 3)) as u8)
            .collect();
        let s_vals: Vec<f64> = (0..outf as usize)
            .map(|j| 0.005 * (1.0 + (j % 7) as f64 * 0.1))
            .collect();
        let s = hrnax_ref::encode_f16_le(&s_vals);
        mem.linears.insert(
            name.to_string(),
            HrnaxLinEntry {
                inf: k,
                outf,
                tier,
                w,
                s,
                su: su_bytes.clone(),
                su_key: Some(42),
            },
        );
    }
    let sink_w = inputs(19, 8, k as usize, Elem::BF16, 0.05);
    mem.put_plain("sink.weight", Dtype::BF16, &[8, u64::from(k)], &sink_w);
    // Add one T4 bank and one T8 bank for `hrnax_bank_streamed`.
    for (name, tier) in [("bank_t4", Tier::T4), ("bank_t8", Tier::T8)] {
        let (e, h, i) = (4u32, 128u32, 128u32);
        mem.banks.insert(
            name.into(),
            HrnaxBankEntry {
                e,
                h,
                i,
                tier,
                gu_w: vec![0x12u8; (e * 2 * i) as usize * tier.row_bytes(h) as usize],
                gu_s: hrnax_ref::encode_f16_le(&vec![0.01; (e * 2 * i) as usize]),
                gu_su: hrnax_ref::encode_f16_le(&vec![1.0; h as usize]),
                dn_w: vec![0x34u8; (e * h) as usize * tier.row_bytes(i) as usize],
                dn_s: hrnax_ref::encode_f16_le(&vec![0.01; (e * h) as usize]),
                dn_su: hrnax_ref::encode_f16_le(&vec![1.0; (e * i) as usize]),
            },
        );
    }

    let b = backend();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxOpts::default(), ScratchPool::default())
            .unwrap(),
    );
    let c = cx().with_hrnax(Arc::clone(&hrnax));
    let up = Uploader::new(Arc::clone(&b));

    // Verify shared `su` is uploaded ONCE across all 5 HR-NAX linears.
    let before = b.memory();
    let lq = Linear::load(&mem, &up, "q", k, 256).unwrap();
    let lr = Linear::load(&mem, &up, "r", k, 128).unwrap();
    let lg = Linear::load(&mem, &up, "g", k, 256).unwrap();
    let lk = Linear::load(&mem, &up, "k", k, 128).unwrap();
    let lv = Linear::load(&mem, &up, "v", k, 128).unwrap();
    let ls = Linear::load(&mem, &up, "sink", k, 8).unwrap();
    let after = b.memory();
    assert!(lq.is_hrnax() && lv.is_hrnax() && !ls.is_hrnax());
    // 5 * (w + s) + 1 shared su + 1 plain sink = 12 buffers (not 16!).
    assert_eq!(after.buffers - before.buffers, 12);
    let want_bytes: u64 = specs
        .iter()
        .map(|&(_, outf, tier)| u64::from(outf) * tier.row_bytes(k) + u64::from(outf) * 2)
        .sum::<u64>()
        + u64::from(k) * 2
        + 8 * u64::from(k) * 2;
    assert_eq!(after.weights_bytes - before.weights_bytes, want_bytes);

    // Verify `hrnax_bank_streamed` uploads both T4 and T8 banks cleanly (6 buffers each)
    // and rejects shape mismatches without allocating.
    let b4 = up
        .hrnax_bank_streamed(&mem, "bank_t4", 4, 128, 128)
        .unwrap();
    let b8 = up
        .hrnax_bank_streamed(&mem, "bank_t8", 4, 128, 128)
        .unwrap();
    assert_eq!(b4.tier, Tier::T4);
    assert_eq!(b8.tier, Tier::T8);
    let mem_before_err = b.memory();
    assert!(matches!(
        up.hrnax_bank_streamed(&mem, "bank_t4", 8, 128, 128),
        Err(ModelError::WeightShape { .. })
    ));
    assert_eq!(b.memory().weights_bytes, mem_before_err.weights_bytes);

    // Verify `apply_wave` runs `hfull_only` ONCE per shared `(x, su)` in BOTH Decode and Prefill
    // and matches sequential `apply` byte-for-byte (0 ULP).
    for (phase, rows) in [(Phase::Decode, 4usize), (Phase::Prefill, 16usize)] {
        let x = inputs(23 + rows as u64, rows, k as usize, Elem::F32, 0.5);
        let xv = upload_f32_as(&b, Elem::F32, &x);
        let outs_wave: Vec<_> = [256, 128, 256, 128, 128, 8]
            .iter()
            .map(|&n| zeros(&b, Elem::F32, rows * n))
            .collect();
        let outs_seq: Vec<_> = [256, 128, 256, 128, 128, 8]
            .iter()
            .map(|&n| zeros(&b, Elem::F32, rows * n))
            .collect();
        let lins = [&lq, &lr, &lg, &lk, &lv, &ls];

        let _ = hrnax.take_launches();
        run(&b, |batch| {
            let calls: Vec<_> = lins
                .iter()
                .zip(outs_wave.iter())
                .map(|(&l, y)| (l, &xv, y))
                .collect();
            Linear::apply_wave(&c, batch, &calls, rows as u32, phase).unwrap();
        });
        let wave_launches = hrnax.take_launches();
        assert_eq!(
            wave_launches.get("hrnax_hfull_only").copied().unwrap_or(0),
            1,
            "phase {phase:?}: expected 1 shared hfull_only launch, got {wave_launches:?}"
        );

        run(&b, |batch| {
            for (&l, y) in lins.iter().zip(outs_seq.iter()) {
                l.apply(&c, batch, &xv, rows as u32, phase, y).unwrap();
            }
        });
        let seq_launches = hrnax.take_launches();
        assert_eq!(
            seq_launches.get("hrnax_hfull_only").copied().unwrap_or(0),
            5,
            "phase {phase:?}: expected 5 sequential hfull_only launches, got {seq_launches:?}"
        );

        for (i, (w_out, s_out)) in outs_wave.iter().zip(outs_seq.iter()).enumerate() {
            assert_eq!(
                read_bytes(&b, w_out),
                read_bytes(&b, s_out),
                "phase {phase:?} linear {i}: apply_wave must be 0-ULP byte-identical to sequential apply"
            );
        }
    }

    // Verify 3-group multi-input Inkling looped/full attention wave (q/r/g share q_n, k uses k_n,
    // v uses v_n — all 5 T8) fuses into 1 `hrnax_hfull_only_multi` + 1 `hrnax_t8_decode_multi`
    // and stays 0-ULP byte-identical to sequential `apply` across M = 1, 2, 4, 7, 8, 16.
    let v_t8_w: Vec<u8> = (0..(128usize * k as usize))
        .map(|j| ((j.wrapping_mul(73)) ^ (j >> 2)) as u8)
        .collect();
    let v_t8_s = hrnax_ref::encode_f16_le(
        &(0..128usize)
            .map(|j| 0.004 * (1.0 + (j % 5) as f64 * 0.1))
            .collect::<Vec<_>>(),
    );
    mem.linears.insert(
        "v_t8".into(),
        HrnaxLinEntry {
            inf: k,
            outf: 128,
            tier: Tier::T8,
            w: v_t8_w,
            s: v_t8_s,
            su: su_bytes,
            su_key: Some(42),
        },
    );
    let lv8 = Linear::load(&mem, &up, "v_t8", k, 128).unwrap();
    let x_all = inputs(99, 3 * 16, k as usize, Elem::F32, 0.5);
    let x_buf = upload_f32_as(&b, Elem::F32, &x_all);
    let lins5 = [&lq, &lr, &lg, &lk, &lv8, &ls];
    let dims5 = [256usize, 128, 256, 128, 128, 8];
    let mut ref_row0: Vec<Option<Vec<u8>>> = vec![None; dims5.len()];
    for &rows in &[1usize, 2, 4, 7, 8, 16] {
        let len = (rows * k as usize) as u64;
        let xq = x_buf.slice(0, len);
        let xk = x_buf.slice(16 * u64::from(k), len);
        let xv = x_buf.slice(32 * u64::from(k), len);
        let xs = [&xq, &xq, &xq, &xk, &xv, &xq];
        let outs_wave: Vec<_> = dims5
            .iter()
            .map(|&n| zeros(&b, Elem::F32, rows * n))
            .collect();
        let outs_seq: Vec<_> = dims5
            .iter()
            .map(|&n| zeros(&b, Elem::F32, rows * n))
            .collect();

        let _ = hrnax.take_launches();
        run(&b, |batch| {
            let calls: Vec<_> = lins5
                .iter()
                .zip(xs.iter())
                .zip(outs_wave.iter())
                .map(|((&l, &x), y)| (l, x, y))
                .collect();
            Linear::apply_wave(&c, batch, &calls, rows as u32, Phase::Decode).unwrap();
        });
        let launches = hrnax.take_launches();
        assert_eq!(
            launches.get("hrnax_hfull_only_multi").copied().unwrap_or(0),
            1,
            "M={rows}: expected 1 batched hfull_only_multi launch, got {launches:?}"
        );
        assert_eq!(launches.get("hrnax_hfull_only").copied().unwrap_or(0), 0);
        assert_eq!(
            launches.get("hrnax_t8_decode_multi").copied().unwrap_or(0),
            1,
            "M={rows}: expected 1 fused t8_decode_multi launch, got {launches:?}"
        );
        assert_eq!(launches.get("hrnax_t8_decode_row").copied().unwrap_or(0), 0);

        run(&b, |batch| {
            for ((&l, &x), y) in lins5.iter().zip(xs.iter()).zip(outs_seq.iter()) {
                l.apply(&c, batch, x, rows as u32, Phase::Decode, y)
                    .unwrap();
            }
        });

        for (i, (w_out, s_out)) in outs_wave.iter().zip(outs_seq.iter()).enumerate() {
            let wb = read_bytes(&b, w_out);
            let sb = read_bytes(&b, s_out);
            assert_eq!(
                wb, sb,
                "3-group multi-input apply_wave M={rows} linear {i}: must be 0-ULP byte-identical"
            );
            let row0 = wb[..dims5[i] * 4].to_vec();
            if let Some(ref base) = ref_row0[i] {
                assert_eq!(
                    &row0, base,
                    "3-group multi-input row-0 invariance violation M={rows} linear {i}"
                );
            } else {
                ref_row0[i] = Some(row0);
            }
        }
    }
}
