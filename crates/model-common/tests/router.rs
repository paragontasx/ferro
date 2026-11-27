//! Tests of the sigmoid router: exact 3-expert case, CPU twin agreement, batch invariance,
//! denominator epsilon, and fused `route_with_buckets`.

#![cfg(target_os = "macos")]
#![allow(clippy::needless_range_loop)]

mod common;

use common::*;
use gpu_rt::Elem;
use hrnax_ref::rng::SplitMix64;
use model_common::{Cx, Router, RouterSpec, Uploader};
use safetensors_mmap::Dtype;

/// Host weights and bias of a trained-looking router: independent normals.
fn weights_of(we: Dtype, experts: usize, hidden: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let e = model_common::source::elem_of(we).unwrap();
    let mut rng = SplitMix64::new(seed + 1);
    let w: Vec<f32> = (0..experts * hidden)
        .map(|_| as_elem(e, (rng.normal_f64() as f32) * 0.02))
        .collect();
    let bias: Vec<f32> = (0..experts)
        .map(|_| ((rng.uniform_f64() as f32) - 0.5) * 0.02)
        .collect();
    (w, bias)
}

fn router_of(
    we: Dtype,
    experts: usize,
    hidden: usize,
    top: usize,
    seed: u64,
) -> (Router<B>, Vec<f32>, Vec<f32>) {
    let b = backend();
    let e = model_common::source::elem_of(we).unwrap();
    let (w, bias) = weights_of(we, experts, hidden, seed);
    (
        Router {
            w: upload_f32_as(&b, e, &w),
            bias: upload_f32_as(&b, Elem::F32, &bias),
            experts: experts as u32,
            hidden: hidden as u32,
            top: top as u32,
            factor: 2.5,
            norm: true,
            eps: 0.0,
        },
        w,
        bias,
    )
}

/// One routing's four outputs as bytes: ids, weights, scores, selection scores.
type Bytes4 = [Vec<u8>; 4];

fn route_bytes(c: &Cx<B>, r: &Router<B>, x: &[f32], rows: usize) -> Bytes4 {
    let b = backend();
    let xv = upload_f32_as(&b, Elem::BF16, x);
    let (top, e) = (r.top as usize, r.experts as usize);
    let v = run(&b, |bt| {
        let ro = r.route(c, bt, &xv, rows as u32).unwrap();
        let out = [
            zeros(&b, Elem::U32, rows * top),
            zeros(&b, Elem::F32, rows * top),
            zeros(&b, Elem::F32, rows * e),
            zeros(&b, Elem::F32, rows * e),
        ];
        for (src, dst) in [&ro.ids, &ro.weights, &ro.scores, &ro.sel].iter().zip(&out) {
            c.ops.copy(bt, src, dst).unwrap();
        }
        out
    })
    .0;
    v.map(|x| read_bytes(&b, &x))
}

fn ids_and_weights(bytes: &Bytes4) -> (Vec<u32>, Vec<f32>) {
    (
        bytes[0]
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        bytes[1]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

#[test]
fn router_three_expert_case() {
    let b = backend();
    let c = cx();
    let router = Router {
        w: upload_f32_as(&b, Elem::F32, &[0.0, 0.0, 1.0, 0.0, -1.0, 0.0]),
        bias: upload_f32_as(&b, Elem::F32, &[0.0, 0.0, 2.0]),
        experts: 3,
        hidden: 2,
        top: 2,
        factor: 2.5,
        norm: true,
        eps: 0.0,
    };
    let x = upload_f32_as(&b, Elem::F32, &[1.0, 1.0]);
    let (ids, w) = run(&b, |bt| {
        let r = router.route(&c, bt, &x, 1).unwrap();
        let (i, w) = (zeros(&b, Elem::U32, 2), zeros(&b, Elem::F32, 2));
        c.ops.copy(bt, &r.ids, &i).unwrap();
        c.ops.copy(bt, &r.weights, &w).unwrap();
        (i, w)
    })
    .0;
    let (ids, w) = (read_u32(&b, &ids), read_f32(&b, &w));
    let s = |v: f64| 1.0 / (1.0 + (-v).exp());
    let mut sum = 0f64;
    for k in 0..2 {
        let want = match ids[k] {
            1 => 2.5 * s(1.0) / (s(1.0) + s(-1.0)),
            2 => 2.5 * s(-1.0) / (s(1.0) + s(-1.0)),
            other => panic!("expert {other} chosen (ids {ids:?})"),
        };
        assert!(
            (f64::from(w[k]) - want).abs() <= 1e-5,
            "weight {} for expert {}, want {want}",
            w[k],
            ids[k]
        );
        sum += f64::from(w[k]);
    }
    assert!(
        ids[0] != ids[1] && (sum - 2.5).abs() <= 1e-5,
        "ids {ids:?}, sum {sum}"
    );
}

#[test]
fn router_matches_twin() {
    let b = backend();
    let c = cx();
    let (mut rows_total, mut inside) = (0usize, 0usize);
    let mut worst_w = 0f64;
    for (experts, hidden, top) in [(128usize, 2304usize, 8usize), (16, 128, 4)] {
        for we in [Dtype::F16, Dtype::BF16, Dtype::F32] {
            for seed in 0..4u64 {
                let (w, bias) = weights_of(we, experts, hidden, seed * 7 + experts as u64);
                let mut src = MemSource::default();
                src.put_plain("m.gate.weight", we, &[experts as u64, hidden as u64], &w);
                src.put_plain("m.gate.bias", Dtype::F32, &[experts as u64], &bias);
                let spec = RouterSpec {
                    weight: "m.gate.weight".into(),
                    bias: "m.gate.bias".into(),
                    experts: experts as u32,
                    hidden: hidden as u32,
                    top: top as u32,
                    factor: 8.0,
                    norm: true,
                    eps: 1e-20,
                };
                let r = Router::load(&src, &Uploader::new(b.clone()), &spec).unwrap();
                for rows in [1usize, 33] {
                    let x = inputs(seed + 100, rows, hidden, Elem::BF16, 1.0);
                    let (ids, wt) = ids_and_weights(&route_bytes(&c, &r, &x, rows));
                    let (tid, tw, _, tsel) =
                        twin_router(&w, &bias, &x, rows, experts, hidden, top, 8.0, true, 1e-20);
                    for row in 0..rows {
                        rows_total += 1;
                        let mut s: Vec<f32> = tsel[row * experts..(row + 1) * experts].to_vec();
                        s.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        if f64::from(s[top - 1] - s[top]) <= 1e-5 {
                            inside += 1;
                            continue;
                        }
                        assert_eq!(
                            &ids[row * top..(row + 1) * top],
                            &tid[row * top..(row + 1) * top],
                            "{we:?} {experts} seed {seed} row {row}"
                        );
                        for k in 0..top {
                            let (g, t) = (wt[row * top + k], tw[row * top + k]);
                            let rel = (f64::from(g) - f64::from(t)).abs() / f64::from(t.abs());
                            worst_w = worst_w.max(rel);
                            assert!(rel <= 1e-6, "{we:?} weight {g} vs {t}");
                        }
                    }
                }
            }
        }
    }
    println!(
        "router vs twin: {rows_total} rows, {inside} inside the 1e-5 margin, worst weight rel {worst_w:.2e}"
    );
    assert!((inside as f64) < 0.01 * rows_total as f64);
}

#[test]
fn router_rows_are_batch_invariant() {
    let c = cx();
    let (r, _, _) = router_of(Dtype::F16, 128, 2304, 8, 3);
    let x = inputs(9, 33, 2304, Elem::BF16, 1.0);
    let full = route_bytes(&c, &r, &x, 33);
    for row in [0usize, 16, 32] {
        let one = route_bytes(&c, &r, &x[row * 2304..(row + 1) * 2304], 1);
        assert_eq!(one[0], full[0][row * 32..(row + 1) * 32], "ids row {row}");
        assert_eq!(
            one[1],
            full[1][row * 32..(row + 1) * 32],
            "weights row {row}"
        );
    }
}

/// `eps` is Inkling 2's `Σs + 1e-20`: with ordinary scores it changes no byte; when every chosen score is
/// far below 1e-20 it dominates the denominator, and the weights follow `s / (Σs + eps)`.
#[test]
fn router_eps_enters_the_denominator() {
    let (b, c) = (backend(), cx());
    let (mut r, _, _) = router_of(Dtype::BF16, 128, 256, 8, 5);
    let x = inputs(11, 9, 256, Elem::BF16, 1.0);
    let zero = route_bytes(&c, &r, &x, 9);
    r.eps = 1e-20;
    assert_eq!(route_bytes(&c, &r, &x, 9), zero);
    let mut tiny = Router {
        w: upload_f32_as(&b, Elem::F32, &[-60.0, -61.0, -70.0]),
        bias: upload_f32_as(&b, Elem::F32, &[0.0, 0.0, 0.0]),
        experts: 3,
        hidden: 1,
        top: 2,
        factor: 8.0,
        norm: true,
        eps: 0.0,
    };
    let x1 = [1.0f32];
    let (ids0, w0) = ids_and_weights(&route_bytes(&c, &tiny, &x1, 1));
    tiny.eps = 1e-20;
    let all = route_bytes(&c, &tiny, &x1, 1);
    let (ids1, w1) = ids_and_weights(&all);
    assert_eq!((ids0.clone(), ids1.clone()), (vec![0, 1], vec![0, 1]));
    let s: Vec<f32> = all[2]
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let total = s[1] + s[0];
    assert!((f64::from(w0[0] + w0[1]) - 8.0).abs() < 1e-5, "{w0:?}");
    let want = [
        (s[0] / (total + 1e-20)) * 8.0,
        (s[1] / (total + 1e-20)) * 8.0,
    ];
    assert_eq!(w1, want, "scores {s:?}");
    assert!(w1[0] + w1[1] < 1e-5, "eps must dominate: {w1:?}");
    tiny.eps = -1.0;
    let xv = upload_f32_as(&b, Elem::BF16, &x1);
    let err = run(&b, |bt| tiny.route(&c, bt, &xv, 1).err()).0;
    assert!(err.is_some_and(|e| e.to_string().contains("eps")));
}

/// Fused `route_with_buckets` must match `route` bit-for-bit on `(ids, weights, scores, sel)` and
/// partition every `(row, slot)` into valid expert buckets across `M = 2, 4, 7, 8, 16`.
#[test]
fn router_route_with_buckets_matches_route_zero_ulp() {
    let (b, c) = (backend(), cx());
    for &(experts, hidden, top) in &[(128usize, 256usize, 8usize), (32, 128, 8)] {
        for norm in [true, false] {
            let (mut r, _, _) = router_of(Dtype::BF16, experts, hidden, top, experts as u64 + 17);
            r.norm = norm;
            r.eps = 1e-20;
            for rows in [2usize, 4, 7, 8, 16] {
                let x = inputs(42 + rows as u64, rows, hidden, Elem::BF16, 1.0);
                let xv = upload_f32_as(&b, Elem::BF16, &x);
                let want = route_bytes(&c, &r, &x, rows);
                let nslots = rows * top;
                let max_cnt = rows.next_power_of_two().clamp(2, 16);
                let (got_b, b_exp, b_cnt, b_rows, b_slots) = run(&b, |bt| {
                    let (ro, bkt) = r.route_with_buckets(&c, bt, &xv, rows as u32).unwrap();
                    let bkt = bkt.expect("buckets for 2..=16 rows");
                    assert_eq!(bkt.max_cnt as usize, max_cnt);
                    let out = [
                        zeros(&b, Elem::U32, nslots),
                        zeros(&b, Elem::F32, nslots),
                        zeros(&b, Elem::F32, rows * experts),
                        zeros(&b, Elem::F32, rows * experts),
                    ];
                    for (src, dst) in [&ro.ids, &ro.weights, &ro.scores, &ro.sel].iter().zip(&out) {
                        c.ops.copy(bt, src, dst).unwrap();
                    }
                    let be = zeros(&b, Elem::U32, nslots);
                    let bc = zeros(&b, Elem::U32, nslots);
                    let br = zeros(&b, Elem::U32, nslots * max_cnt);
                    let bs = zeros(&b, Elem::U32, nslots * max_cnt);
                    c.ops.copy(bt, &bkt.b_exp, &be).unwrap();
                    c.ops.copy(bt, &bkt.b_cnt, &bc).unwrap();
                    c.ops.copy(bt, &bkt.b_rows, &br).unwrap();
                    c.ops.copy(bt, &bkt.b_slots, &bs).unwrap();
                    (out, be, bc, br, bs)
                })
                .0;
                let got: Bytes4 = got_b.map(|v| read_bytes(&b, &v));
                assert_eq!(got[0], want[0], "ids E={experts} norm={norm} rows={rows}");
                assert_eq!(
                    got[1], want[1],
                    "weights E={experts} norm={norm} rows={rows}"
                );
                assert_eq!(
                    got[2], want[2],
                    "scores E={experts} norm={norm} rows={rows}"
                );
                assert_eq!(got[3], want[3], "sel E={experts} norm={norm} rows={rows}");

                let (ids, _) = ids_and_weights(&got);
                let (be, bc, br, bs) = (
                    read_u32(&b, &b_exp),
                    read_u32(&b, &b_cnt),
                    read_u32(&b, &b_rows),
                    read_u32(&b, &b_slots),
                );
                let mut seen = vec![false; nslots];
                let mut total_cnt = 0usize;
                for bi in 0..nslots {
                    let cnt = bc[bi] as usize;
                    assert!(cnt <= max_cnt);
                    total_cnt += cnt;
                    for j in 0..cnt {
                        let slot = bs[bi * max_cnt + j] as usize;
                        let row = br[bi * max_cnt + j] as usize;
                        assert_eq!(row, slot / top);
                        assert_eq!(be[bi], ids[slot]);
                        assert!(!seen[slot], "duplicate slot {slot} in buckets");
                        seen[slot] = true;
                    }
                }
                assert_eq!(total_cnt, nslots);
                assert!(seen.into_iter().all(|v| v));
            }
        }
    }
}

#[test]
fn router_prefill_nax_matches_decode_and_is_chunk_invariant() {
    use gpu_rt::Backend;

    let rel_rms = |a: &[f32], b: &[f32]| -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = f64::from(x) - f64::from(y);
            num += d * d;
            den += f64::from(y) * f64::from(y);
        }
        (num / den.max(1e-30)).sqrt()
    };
    let b = backend();
    let cx = cx();
    for &(experts, hidden, top, norm, seed) in &[
        (128usize, 256usize, 8usize, true, 901u64),
        (64, 256, 4, false, 902),
        (192, 256, 8, true, 903),
    ] {
        let (mut r, _, _) = router_of(Dtype::BF16, experts, hidden, top, seed);
        r.norm = norm;
        r.eps = 1e-20;
        let rows = 40usize;
        let mut rng = SplitMix64::new(seed ^ 0x55AA);
        let x: Vec<f32> = (0..rows * hidden)
            .map(|_| rng.normal_f64() as f32)
            .collect();

        let run_one =
            |prefill: bool, slice: &[f32], nr: usize| -> (Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
                let xv = upload_f32_as(&b, Elem::F32, slice);
                let mut batch = b.begin();
                let out = if prefill {
                    r.route_prefill(&cx, &mut batch, &xv, nr as u32).unwrap()
                } else {
                    r.route(&cx, &mut batch, &xv, nr as u32).unwrap()
                };
                b.wait(b.commit(batch)).unwrap();
                (
                    read_u32(&b, &out.ids),
                    read_f32(&b, &out.weights),
                    read_f32(&b, &out.scores),
                    read_f32(&b, &out.sel),
                )
            };

        let (dec_ids, dec_w, dec_s, dec_sel) = run_one(false, &x, rows);
        let (pf_ids, pf_w, pf_s, pf_sel) = run_one(true, &x, rows);
        let s_err = rel_rms(&pf_s, &dec_s);
        let sel_err = rel_rms(&pf_sel, &dec_sel);
        let w_err = rel_rms(&pf_w, &dec_w);
        assert!(
            s_err <= 1e-6 && sel_err <= 1e-6 && w_err <= 1e-5,
            "E={experts} top={top} norm={norm}: prefill vs decode s={s_err:e} sel={sel_err:e} w={w_err:e}"
        );
        assert_eq!(pf_ids, dec_ids, "E={experts} top={top}: ids mismatch");

        // Strict 0-ULP chunk invariance across row counts 1, 5, 16, 18 (= 40 total).
        let mut off = 0usize;
        for chunk in [1usize, 5, 16, 18] {
            let (ci, cw, cs, csel) = run_one(true, &x[off * hidden..(off + chunk) * hidden], chunk);
            assert_eq!(ci, pf_ids[off * top..(off + chunk) * top]);
            assert_eq!(
                cw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pf_w[off * top..(off + chunk) * top]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "E={experts} chunk={chunk}: weights not 0-ULP chunk-invariant"
            );
            assert_eq!(
                cs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pf_s[off * experts..(off + chunk) * experts]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "E={experts} chunk={chunk}: scores not 0-ULP chunk-invariant"
            );
            assert_eq!(
                csel.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                pf_sel[off * experts..(off + chunk) * experts]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "E={experts} chunk={chunk}: sel not 0-ULP chunk-invariant"
            );
            off += chunk;
        }
    }
}
