//! `topk_small`, `argmax` and `sort_slots` against their twins.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::Elem;
use hrnax_ref::rng::SplitMix64;
use ops::cpu;

/// Scores with many ties, signed zeros and infinities; `nan` adds NaNs.
fn awkward(seed: u64, n: usize, nan: bool) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed ^ 0xA11);
    (0..n)
        .map(|_| match rng.below(10) {
            0 => 0.0,
            1 => -0.0,
            2 => f32::NEG_INFINITY,
            3 if nan => f32::NAN,
            4 => f32::INFINITY,
            _ => (rng.below(9) as f32 - 4.0) * 0.125, // few distinct values: ties everywhere
        })
        .collect()
}

fn topk_case(x: &[f32], rows: usize, n: usize, k: usize) {
    let xv = upload(Elem::F32, x);
    let ids = zeros(Elem::U32, rows * k);
    run(|b| {
        ops()
            .topk_small(b, &xv, rows as u32, n as u32, k as u32, &ids)
            .unwrap()
    });
    assert_eq!(
        read_u32(&ids),
        cpu::topk_small(x, rows, n, k),
        "topk n{n} k{k}"
    );
}

#[test]
fn topk_small_orders_ties_by_index() {
    for seed in 0..SEEDS {
        for n in [16usize, 288, 4096] {
            for k in [1usize, 4, 8, 16, 32] {
                if k > n {
                    continue;
                }
                let rows = 3;
                topk_case(&awkward(seed * 13 + n as u64, rows * n, false), rows, n, k);
                topk_case(
                    &values(seed + n as u64, rows * n, Elem::F32, 1.0),
                    rows,
                    n,
                    k,
                );
            }
        }
    }
    // Spelled out: equal values keep index order, −0 equals +0.
    let x = [1.0f32, 0.0, 2.0, -0.0, 2.0, 0.0, -1.0, 1.0];
    let xv = upload(Elem::F32, &x);
    let ids = zeros(Elem::U32, 8);
    run(|b| ops().topk_small(b, &xv, 1, 8, 8, &ids).unwrap());
    assert_eq!(read_u32(&ids), vec![2, 4, 0, 7, 1, 3, 5, 6]);
}

#[test]
fn topk_small_takes_nan_last() {
    for seed in 0..SEEDS {
        for n in [16usize, 288, 4096] {
            let rows = 2;
            topk_case(&awkward(seed * 7 + 1, rows * n, true), rows, n, 32.min(n));
        }
    }
    let x = [f32::NAN, f32::NEG_INFINITY, f32::NAN, -5.0];
    let xv = upload(Elem::F32, &x);
    let ids = zeros(Elem::U32, 4);
    run(|b| ops().topk_small(b, &xv, 1, 4, 4, &ids).unwrap());
    assert_eq!(read_u32(&ids), vec![3, 1, 0, 2]);
}

#[test]
fn argmax_lowest_index_at_vocab_width() {
    for seed in 0..SEEDS {
        for n in [1024usize, 154_880] {
            let rows = 3;
            let mut x = values(seed + 40, rows * n, Elem::F32, 3.0);
            // Ties at the maximum, a NaN, signed zeros.
            x[5] = 100.0;
            x[n - 7] = 100.0;
            x[n + 9] = f32::NAN;
            x[n + 10] = 200.0;
            x[n + 11] = 200.0;
            for v in &mut x[2 * n..3 * n] {
                *v = if *v > 0.0 { -0.0 } else { 0.0 };
            }
            let xv = upload(Elem::F32, &x);
            let out = zeros(Elem::U32, rows);
            run(|b| ops().argmax(b, &xv, rows as u32, n as u32, &out).unwrap());
            let got = read_u32(&out);
            assert_eq!(got, cpu::argmax(&x, rows, n), "argmax n{n}");
            assert_eq!(got[0], 5);
            assert_eq!(got[1], 10);
            assert_eq!(got[2], 0);
        }
    }
    let x = [f32::NAN, f32::NAN, -1.0, f32::NAN];
    let xv = upload(Elem::F32, &x);
    let out = zeros(Elem::U32, 1);
    run(|b| ops().argmax(b, &xv, 1, 4, &out).unwrap());
    assert_eq!(read_u32(&out), vec![2]);

    // All-NaN returns 0 on both single-stage and 2-stage parallel widths, plus Qwen4 248,320 width
    // with exact tie-breaking across partition boundaries.
    for n in [64usize, 248_320] {
        let all_nan = vec![f32::NAN; n];
        let nv = upload(Elem::F32, &all_nan);
        let nout = zeros(Elem::U32, 1);
        run(|b| ops().argmax(b, &nv, 1, n as u32, &nout).unwrap());
        assert_eq!(read_u32(&nout), vec![0], "all-NaN argmax n{n}");
    }
    let n_q4 = 248_320usize;
    let mut q4 = values(99, 2 * n_q4, Elem::F32, 3.0);
    q4[4095] = 500.0;
    q4[4096] = 500.0; // tie across partition boundary -> lowest index 4095
    q4[n_q4 + 248_319] = 600.0; // max at very last element
    let qv = upload(Elem::F32, &q4);
    let qout = zeros(Elem::U32, 2);
    run(|b| ops().argmax(b, &qv, 2, n_q4 as u32, &qout).unwrap());
    assert_eq!(read_u32(&qout), vec![4095, 248_319]);
}

#[test]
fn sort_slots_equals_the_host_sort() {
    for seed in 0..SEEDS {
        for n in [8usize, 64, 4800, 16_384] {
            for experts in [16u32, 288, 512] {
                let mut rng = SplitMix64::new(seed * 1000 + n as u64 + u64::from(experts));
                // Skewed: a few hot experts, as a router gives.
                let ids: Vec<u32> = (0..n)
                    .map(|_| {
                        if rng.below(2) == 0 {
                            rng.below(4) as u32
                        } else {
                            rng.below(u64::from(experts)) as u32
                        }
                    })
                    .collect();
                let iv = upload_u32(&ids);
                let (sv, ov) = (zeros(Elem::U32, n), zeros(Elem::I32, n));
                run(|b| ops().sort_slots(b, &iv, experts, &sv, &ov).unwrap());
                let (hs, ho) = hrnax_kernels::sort_slots(&ids);
                assert_eq!(read_u32(&sv), hs, "sorted n{n} e{experts}");
                assert_eq!(read_i32(&ov), ho, "order n{n} e{experts}");
                assert_eq!((hs.clone(), ho.clone()), cpu::sort_slots(&ids));
            }
        }
    }
}
