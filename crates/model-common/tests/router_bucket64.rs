//! 0-ULP bit-exact parity tests for `Router::route_with_buckets` across `2 <= rows <= 64`,
//! `E <= 256`, `TOP <= 16`, `NORM ∈ {true, false}`, and edge cases (`NaN`, `-0.0`/`+0.0`,
//! `±Inf`, and lowest-index tie-breaking) versus `Router::route` + `hrnax_kernels::n0_bucket_plan`.

#![cfg(target_os = "macos")]
#![allow(clippy::needless_range_loop)]

mod common;

use std::collections::BTreeMap;

use common::*;
use gpu_rt::{Arg, Elem, TemplateValue};
use hrnax_ref::rng::SplitMix64;
use model_common::defs::{ROUTER_TOPK_BUCKET, ROUTER_TOPK_WEIGHTS, int};
use model_common::{Cx, Router};
use safetensors_mmap::Dtype;

struct BucketReadout {
    b_exp: Vec<u32>,
    b_cnt: Vec<u32>,
    b_rows: Vec<u32>,
    b_slots: Vec<u32>,
}

/// Validates exact parity of fused `(b_exp, b_cnt, b_rows, b_slots)` vs `moe_bucket_plan`
/// (`n0_bucket_plan`) and exact partition of `ids`.
fn assert_buckets_match(
    got: &BucketReadout,
    want: &BucketReadout,
    ids: &[u32],
    rows: usize,
    top: usize,
    cap: usize,
    label: &str,
) {
    let nslots = rows * top;
    assert_eq!(got.b_cnt, want.b_cnt, "{label}: b_cnt mismatch");
    assert_eq!(got.b_exp.len(), nslots);
    assert_eq!(got.b_rows.len(), nslots * cap);
    assert_eq!(got.b_slots.len(), nslots * cap);

    let mut seen_got = vec![false; nslots];
    let mut got_by_exp: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    let mut want_by_exp: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
    let mut total = 0usize;

    for bi in 0..nslots {
        let cnt = got.b_cnt[bi] as usize;
        assert!(cnt <= cap, "{label}: bucket {bi} cnt={cnt} > cap={cap}");
        if cnt == 0 {
            continue;
        }
        assert_eq!(
            got.b_exp[bi], want.b_exp[bi],
            "{label}: active bucket {bi} b_exp mismatch"
        );
        let exp = got.b_exp[bi];
        total += cnt;
        for j in 0..cnt {
            let gs = got.b_slots[bi * cap + j];
            let gr = got.b_rows[bi * cap + j];
            assert!((gs as usize) < nslots, "{label}: slot {gs} OOB");
            assert_eq!(
                gr as usize,
                (gs as usize) / top,
                "{label}: row/slot mismatch at bi={bi}, j={j}"
            );
            assert_eq!(
                ids[gs as usize], exp,
                "{label}: ids[{gs}]={} != b_exp[{bi}]={exp}",
                ids[gs as usize]
            );
            assert!(!seen_got[gs as usize], "{label}: duplicate slot {gs}");
            seen_got[gs as usize] = true;
            got_by_exp.entry(exp).or_default().push((gs, gr));

            let ws = want.b_slots[bi * cap + j];
            let wr = want.b_rows[bi * cap + j];
            assert_eq!(wr as usize, (ws as usize) / top);
            assert_eq!(ids[ws as usize], exp);
            want_by_exp.entry(exp).or_default().push((ws, wr));
        }
    }
    assert_eq!(total, nslots, "{label}: total bucketed slots");
    assert!(seen_got.into_iter().all(|v| v), "{label}: missing slot");
    for pairs in got_by_exp.values_mut() {
        pairs.sort_unstable();
    }
    for pairs in want_by_exp.values_mut() {
        pairs.sort_unstable();
    }
    assert_eq!(
        got_by_exp, want_by_exp,
        "{label}: per-expert (slot, row) partition mismatch"
    );
}

fn router_with(
    b: &std::sync::Arc<B>,
    we: Dtype,
    experts: usize,
    hidden: usize,
    top: usize,
    norm: bool,
    seed: u64,
) -> Router<B> {
    let e = model_common::source::elem_of(we).unwrap();
    let mut rng = SplitMix64::new(seed);
    let w: Vec<f32> = (0..experts * hidden)
        .map(|_| as_elem(e, (rng.normal_f64() as f32) * 0.05))
        .collect();
    let bias: Vec<f32> = (0..experts)
        .map(|_| ((rng.uniform_f64() as f32) - 0.5) * 0.04)
        .collect();
    Router {
        w: upload_f32_as(b, e, &w),
        bias: upload_f32_as(b, Elem::F32, &bias),
        experts: experts as u32,
        hidden: hidden as u32,
        top: top as u32,
        factor: 2.5,
        norm,
        eps: 1e-20,
    }
}

fn run_and_compare_router(
    b: &std::sync::Arc<B>,
    c: &Cx<B>,
    r: &Router<B>,
    xv: &V,
    rows: usize,
    label: &str,
) {
    let experts = r.experts as usize;
    let top = r.top as usize;
    let nslots = rows * top;
    let cap = rows.next_power_of_two().clamp(2, 64);

    // Reference: Router::route + hrnax.n0_bucket_plan.
    let (ref_ids, ref_w, ref_scores, ref_sel, ref_be, ref_bc, ref_br, ref_bs) = run(b, |bt| {
        let ro = r.route(c, bt, xv, rows as u32).unwrap();
        let bk = c
            .hrnax()
            .unwrap()
            .n0_bucket_plan(bt, &ro.ids, rows as u32, r.top, r.experts, cap as u32)
            .unwrap();
        let out_ids = zeros(b, Elem::U32, nslots);
        let out_w = zeros(b, Elem::F32, nslots);
        let out_scores = zeros(b, Elem::F32, rows * experts);
        let out_sel = zeros(b, Elem::F32, rows * experts);
        let be = zeros(b, Elem::U32, nslots);
        let bc = zeros(b, Elem::U32, nslots);
        let br = zeros(b, Elem::U32, nslots * cap);
        let bs = zeros(b, Elem::U32, nslots * cap);
        c.ops.copy(bt, &ro.ids, &out_ids).unwrap();
        c.ops.copy(bt, &ro.weights, &out_w).unwrap();
        c.ops.copy(bt, &ro.scores, &out_scores).unwrap();
        c.ops.copy(bt, &ro.sel, &out_sel).unwrap();
        c.ops.copy(bt, &bk.b_exp, &be).unwrap();
        c.ops.copy(bt, &bk.b_cnt, &bc).unwrap();
        c.ops.copy(bt, &bk.b_rows, &br).unwrap();
        c.ops.copy(bt, &bk.b_slots, &bs).unwrap();
        (out_ids, out_w, out_scores, out_sel, be, bc, br, bs)
    })
    .0;

    // Fused: Router::route_with_buckets.
    let (got_ids, got_w, got_scores, got_sel, got_be, got_bc, got_br, got_bs) = run(b, |bt| {
        let (ro, bkt) = r.route_with_buckets(c, bt, xv, rows as u32).unwrap();
        let bkt = bkt.expect("route_with_buckets must return Some for 2..=64");
        assert_eq!(bkt.max_cnt as usize, cap, "{label}: max_cnt");
        let out_ids = zeros(b, Elem::U32, nslots);
        let out_w = zeros(b, Elem::F32, nslots);
        let out_scores = zeros(b, Elem::F32, rows * experts);
        let out_sel = zeros(b, Elem::F32, rows * experts);
        let be = zeros(b, Elem::U32, nslots);
        let bc = zeros(b, Elem::U32, nslots);
        let br = zeros(b, Elem::U32, nslots * cap);
        let bs = zeros(b, Elem::U32, nslots * cap);
        c.ops.copy(bt, &ro.ids, &out_ids).unwrap();
        c.ops.copy(bt, &ro.weights, &out_w).unwrap();
        c.ops.copy(bt, &ro.scores, &out_scores).unwrap();
        c.ops.copy(bt, &ro.sel, &out_sel).unwrap();
        c.ops.copy(bt, &bkt.b_exp, &be).unwrap();
        c.ops.copy(bt, &bkt.b_cnt, &bc).unwrap();
        c.ops.copy(bt, &bkt.b_rows, &br).unwrap();
        c.ops.copy(bt, &bkt.b_slots, &bs).unwrap();
        (out_ids, out_w, out_scores, out_sel, be, bc, br, bs)
    })
    .0;

    assert_eq!(
        read_bytes(b, &got_ids),
        read_bytes(b, &ref_ids),
        "{label}: ids"
    );
    assert_eq!(
        read_bytes(b, &got_w),
        read_bytes(b, &ref_w),
        "{label}: weights"
    );
    assert_eq!(
        read_bytes(b, &got_scores),
        read_bytes(b, &ref_scores),
        "{label}: scores"
    );
    assert_eq!(
        read_bytes(b, &got_sel),
        read_bytes(b, &ref_sel),
        "{label}: sel"
    );

    let ids = read_u32(b, &got_ids);
    let got_bk = BucketReadout {
        b_exp: read_u32(b, &got_be),
        b_cnt: read_u32(b, &got_bc),
        b_rows: read_u32(b, &got_br),
        b_slots: read_u32(b, &got_bs),
    };
    let want_bk = BucketReadout {
        b_exp: read_u32(b, &ref_be),
        b_cnt: read_u32(b, &ref_bc),
        b_rows: read_u32(b, &ref_br),
        b_slots: read_u32(b, &ref_bs),
    };
    assert_buckets_match(&got_bk, &want_bk, &ids, rows, top, cap, label);
}

#[test]
fn route_with_buckets_zero_ulp_up_to_64_rows() {
    let (b, c) = (backend(), cx());
    let row_counts = [2usize, 8, 16, 17, 24, 32, 48, 64];
    for &experts in &[32usize, 128, 256] {
        for &top in &[4usize, 8] {
            for norm in [true, false] {
                let hidden = 128usize;
                let seed = (experts as u64) * 1009 + (top as u64) * 37 + u64::from(norm);
                let r = router_with(&b, Dtype::BF16, experts, hidden, top, norm, seed);
                for &rows in &row_counts {
                    let x = inputs(seed ^ (rows as u64 * 97), rows, hidden, Elem::BF16, 1.0);
                    let xv = upload_f32_as(&b, Elem::BF16, &x);
                    let label = format!("E={experts} TOP={top} NORM={norm} rows={rows}");
                    run_and_compare_router(&b, &c, &r, &xv, rows, &label);
                }
            }
        }
    }

    // Stress maximum TG SRAM configuration: MAX_R = 64, TOP = 16, E = 256 (1024 slots).
    let r_max = router_with(&b, Dtype::BF16, 256, 128, 16, true, 0xFACE_B00C);
    let x_max = inputs(0x1234_5678, 64, 128, Elem::BF16, 1.0);
    let xv_max = upload_f32_as(&b, Elem::BF16, &x_max);
    run_and_compare_router(
        &b,
        &c,
        &r_max,
        &xv_max,
        64,
        "E=256 TOP=16 NORM=true rows=64",
    );

    // Verify out-of-range row counts (1 and 65) cleanly return None buckets.
    let x1 = upload_f32_as(&b, Elem::BF16, &inputs(1, 1, 128, Elem::BF16, 1.0));
    let x65 = upload_f32_as(&b, Elem::BF16, &inputs(65, 65, 128, Elem::BF16, 1.0));
    run(&b, |bt| {
        assert!(
            r_max
                .route_with_buckets(&c, bt, &x1, 1)
                .unwrap()
                .1
                .is_none()
        );
        assert!(
            r_max
                .route_with_buckets(&c, bt, &x65, 65)
                .unwrap()
                .1
                .is_none()
        );
    });
}

/// Tests NaN biases and exact multi-expert ties through `Router::route_with_buckets` across
/// `MAX_R ∈ {16, 32, 64}` boundaries (`rows ∈ {16, 17, 32, 48, 64}`).
#[test]
fn route_with_buckets_nan_and_exact_ties() {
    let (b, c) = (backend(), cx());
    let experts = 128usize;
    let hidden = 128usize;
    let top = 8usize;

    let mut rng = SplitMix64::new(0xDEAD_BEEF);
    let mut w = vec![0.0f32; experts * hidden];
    for e in 0..experts {
        for h in 0..hidden {
            w[e * hidden + h] = (rng.normal_f64() as f32) * 0.05;
        }
    }
    // Force exact duplicate weights & biases across multiple expert clusters to create exact ties.
    for &(dst, src) in &[(1, 0), (2, 0), (3, 0), (35, 34), (67, 66), (127, 0)] {
        let (d0, s0) = (dst * hidden, src * hidden);
        for h in 0..hidden {
            w[d0 + h] = w[s0 + h];
        }
    }
    let mut bias: Vec<f32> = (0..experts)
        .map(|e| {
            if matches!(e, 0 | 1 | 2 | 3 | 127) {
                0.75 // tied winners — must break by lowest index (0, 1, 2, 3, 127)
            } else if matches!(e, 10 | 31 | 32 | 63 | 64 | 95 | 126) {
                f32::NAN // NaNs — must rank strictly below all finite values
            } else {
                0.0
            }
        })
        .collect();
    bias[35] = bias[34];
    bias[67] = bias[66];

    let r = Router {
        w: upload_f32_as(&b, Elem::F32, &w),
        bias: upload_f32_as(&b, Elem::F32, &bias),
        experts: experts as u32,
        hidden: hidden as u32,
        top: top as u32,
        factor: 2.5,
        norm: true,
        eps: 1e-20,
    };

    for &rows in &[16usize, 17, 32, 48, 64] {
        let x = inputs(777 + rows as u64, rows, hidden, Elem::F32, 1.0);
        let xv = upload_f32_as(&b, Elem::F32, &x);
        run_and_compare_router(&b, &c, &r, &xv, rows, &format!("ties+nan rows={rows}"));
    }
}

/// Direct kernel test of `ROUTER_TOPK_BUCKET` vs `ROUTER_TOPK_WEIGHTS` + `n0_bucket_plan` on
/// adversarial IEEE-754 inputs (`-0.0`, `+0.0`, `-Inf`, `+Inf`, quiet/negative `NaN`, all-NaN
/// rows, and exact ties) across `rows ∈ {2, 16, 17, 32, 48, 64}`.
#[test]
fn router_topk_bucket_ieee754_special_values_zero_ulp() {
    let (b, c) = (backend(), cx());
    let experts = 128u32;
    let top = 8u32;
    let factor = 2.5f32;
    let eps = 1e-20f32;

    for norm in [true, false] {
        for &rows in &[2u32, 16, 17, 32, 48, 64] {
            let nr = rows as usize;
            let e = experts as usize;
            let nslots = nr * top as usize;
            let cap = rows.next_power_of_two().clamp(2, 64);
            let max_r = if rows <= 16 {
                16u32
            } else if rows <= 32 {
                32u32
            } else {
                64u32
            };

            let mut rng = SplitMix64::new(0x517C_C1B7 ^ u64::from(rows) ^ u64::from(norm));
            let mut sel = vec![0.0f32; nr * e];
            let mut scores = vec![0.0f32; nr * e];
            for row in 0..nr {
                for j in 0..e {
                    scores[row * e + j] = 0.05 + 0.9 * (rng.uniform_f64() as f32);
                    sel[row * e + j] = (rng.normal_f64() as f32) * 0.5;
                }
                match row % 6 {
                    0 => {
                        // -0.0 and +0.0 ties across multiple simdgroup lanes: must tie-break by lowest index.
                        for j in 0..e {
                            sel[row * e + j] = -1.0;
                        }
                        sel[row * e + 3] = -0.0f32;
                        sel[row * e + 7] = 0.0f32;
                        sel[row * e + 33] = -0.0f32;
                        sel[row * e + 65] = 0.0f32;
                        sel[row * e + 99] = -0.0f32;
                    }
                    1 => {
                        // Mix of +Inf, -Inf, quiet NaN, and negative NaN.
                        sel[row * e + 5] = f32::INFINITY;
                        sel[row * e + 37] = f32::INFINITY;
                        sel[row * e + 12] = f32::NEG_INFINITY;
                        sel[row * e + 1] = f32::NAN;
                        sel[row * e + 64] = f32::from_bits(0xFFC0_0001);
                    }
                    2 => {
                        // Entire row is NaN: must deterministically pick experts 0..top.
                        for j in 0..e {
                            sel[row * e + j] = if j % 2 == 0 {
                                f32::NAN
                            } else {
                                f32::from_bits(0xFFC0_0000 | (j as u32 + 1))
                            };
                        }
                    }
                    3 => {
                        // Entire row is -Inf: must rank above NaN and tie-break lowest index.
                        for j in 0..e {
                            sel[row * e + j] = f32::NEG_INFINITY;
                        }
                        sel[row * e] = f32::NAN;
                        sel[row * e + 2] = f32::NAN;
                    }
                    4 => {
                        // Exact 16-way tie at negative subnormal.
                        for j in 0..e {
                            sel[row * e + j] = -10.0;
                        }
                        for &idx in &[4, 15, 31, 32, 40, 63, 64, 70, 95, 96, 120, 127] {
                            sel[row * e + idx] = f32::from_bits(0x8000_0001);
                        }
                    }
                    _ => {}
                }
            }

            let sel_v = upload_f32_as(&b, Elem::F32, &sel);
            let scores_v = upload_f32_as(&b, Elem::F32, &scores);

            let (ref_ids, ref_w, ref_be, ref_bc, ref_br, ref_bs) = run(&b, |bt| {
                let ids = zeros(&b, Elem::U32, nslots);
                let weights = zeros(&b, Elem::F32, nslots);
                let p = ROUTER_TOPK_WEIGHTS
                    .pipe(
                        &c,
                        &[
                            ("E", int(experts)),
                            ("TOP", int(top)),
                            ("NORM", TemplateValue::Bool(norm)),
                        ],
                        &[
                            (Elem::F32, false),
                            (Elem::F32, false),
                            (Elem::F32, true),
                            (Elem::F32, true),
                        ],
                        &[Elem::U32, Elem::F32],
                    )
                    .unwrap();
                ROUTER_TOPK_WEIGHTS
                    .launch(
                        &c,
                        bt,
                        &p,
                        &[
                            Arg::Buf(&sel_v),
                            Arg::Buf(&scores_v),
                            Arg::scalar_f32(factor),
                            Arg::scalar_f32(eps),
                        ],
                        &[&ids, &weights],
                        [rows * 32, 1, 1],
                        [32, 1, 1],
                    )
                    .unwrap();
                let bk = c
                    .hrnax()
                    .unwrap()
                    .n0_bucket_plan(bt, &ids, rows, top, experts, cap)
                    .unwrap();
                let be = zeros(&b, Elem::U32, nslots);
                let bc = zeros(&b, Elem::U32, nslots);
                let br = zeros(&b, Elem::U32, nslots * cap as usize);
                let bs = zeros(&b, Elem::U32, nslots * cap as usize);
                c.ops.copy(bt, &bk.b_exp, &be).unwrap();
                c.ops.copy(bt, &bk.b_cnt, &bc).unwrap();
                c.ops.copy(bt, &bk.b_rows, &br).unwrap();
                c.ops.copy(bt, &bk.b_slots, &bs).unwrap();
                (ids, weights, be, bc, br, bs)
            })
            .0;

            let (got_ids, got_w, got_be, got_bc, got_br, got_bs) = run(&b, |bt| {
                let ids = zeros(&b, Elem::U32, nslots);
                let weights = zeros(&b, Elem::F32, nslots);
                let be = zeros(&b, Elem::U32, nslots);
                let bc = zeros(&b, Elem::U32, nslots);
                let br = zeros(&b, Elem::U32, nslots * cap as usize);
                let bs = zeros(&b, Elem::U32, nslots * cap as usize);
                let q = ROUTER_TOPK_BUCKET
                    .pipe(
                        &c,
                        &[
                            ("E", int(experts)),
                            ("TOP", int(top)),
                            ("CAP", int(cap)),
                            ("MAX_R", int(max_r)),
                            ("NORM", TemplateValue::Bool(norm)),
                        ],
                        &[
                            (Elem::F32, false),
                            (Elem::F32, false),
                            (Elem::U32, true),
                            (Elem::F32, true),
                            (Elem::F32, true),
                        ],
                        &[
                            Elem::U32,
                            Elem::F32,
                            Elem::U32,
                            Elem::U32,
                            Elem::U32,
                            Elem::U32,
                        ],
                    )
                    .unwrap();
                ROUTER_TOPK_BUCKET
                    .launch(
                        &c,
                        bt,
                        &q,
                        &[
                            Arg::Buf(&sel_v),
                            Arg::Buf(&scores_v),
                            Arg::scalar_u32(rows),
                            Arg::scalar_f32(factor),
                            Arg::scalar_f32(eps),
                        ],
                        &[&ids, &weights, &be, &bc, &br, &bs],
                        [256, 1, 1],
                        [256, 1, 1],
                    )
                    .unwrap();
                (ids, weights, be, bc, br, bs)
            })
            .0;

            let label = format!("ieee754 norm={norm} rows={rows}");
            let ids_got = read_u32(&b, &got_ids);
            let ids_ref = read_u32(&b, &ref_ids);
            assert_eq!(ids_got, ids_ref, "{label}: ids");
            assert_eq!(
                read_bytes(&b, &got_w),
                read_bytes(&b, &ref_w),
                "{label}: weights"
            );

            // Spot-check expected exact ordering on crafted rows.
            assert_eq!(
                &ids_got[0..5],
                &[3, 7, 33, 65, 99],
                "{label}: -0/+0 tie-break"
            );
            if nr >= 3 {
                assert_eq!(
                    &ids_got[2 * top as usize..3 * top as usize],
                    &(0..top).collect::<Vec<_>>()[..],
                    "{label}: all-NaN row must select 0..top"
                );
            }
            if nr >= 4 {
                // Row 3 has NaN at indices 0 and 2, -Inf everywhere else -> must pick 1, 3, 4, 5, 6, 7, 8, 9.
                assert_eq!(
                    &ids_got[3 * top as usize..4 * top as usize],
                    &[1, 3, 4, 5, 6, 7, 8, 9],
                    "{label}: -Inf must beat NaN"
                );
            }

            let got_bk = BucketReadout {
                b_exp: read_u32(&b, &got_be),
                b_cnt: read_u32(&b, &got_bc),
                b_rows: read_u32(&b, &got_br),
                b_slots: read_u32(&b, &got_bs),
            };
            let want_bk = BucketReadout {
                b_exp: read_u32(&b, &ref_be),
                b_cnt: read_u32(&b, &ref_bc),
                b_rows: read_u32(&b, &ref_br),
                b_slots: read_u32(&b, &ref_bs),
            };
            assert_buckets_match(
                &got_bk,
                &want_bk,
                &ids_got,
                nr,
                top as usize,
                cap as usize,
                &label,
            );
        }
    }
}
