//! Generic small ops Inkling 2 needs (depth attention, tanh soft cap, L2 clip, vocab top-k) against FP64
//! references, and their row rule: a row's bytes do not depend on how many rows share the launch.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::Elem;

/// GPU (FP32 arithmetic) vs FP64: relative RMS over a whole output.
const BAR: f64 = 2e-6;

fn rel_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output");
        e += (f64::from(*g) - w).powi(2);
        s += w * w;
    }
    (e / s.max(1e-300)).sqrt()
}

fn f64s(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// FP64 depth attention: rows `stack[b][row] ++ [part[row]]`, one output per query.
#[allow(clippy::too_many_arguments)]
fn depth_ref(
    stack: &[f64],
    nb: usize,
    part: &[f64],
    rows: usize,
    d: usize,
    q: &[f64],
    nq: usize,
    scale: f64,
) -> Vec<f64> {
    let mut out = Vec::with_capacity(rows * nq * d);
    for r in 0..rows {
        let rs: Vec<&[f64]> = (0..nb)
            .map(|b| &stack[(b * rows + r) * d..(b * rows + r + 1) * d])
            .chain(std::iter::once(&part[r * d..(r + 1) * d]))
            .collect();
        for qi in 0..nq {
            let qq = &q[qi * d..(qi + 1) * d];
            let s: Vec<f64> = rs
                .iter()
                .map(|x| x.iter().zip(qq).map(|(a, b)| a * b).sum::<f64>() * scale)
                .collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for i in 0..d {
                out.push(e.iter().zip(&rs).map(|(w, x)| w / z * x[i]).sum());
            }
        }
    }
    out
}

#[test]
fn depth_attention_matches_fp64_and_keeps_rows_apart() {
    let d = 2304usize;
    let scale = (1.0 / (d as f64).sqrt()) as f32;
    let mut worst = 0f64;
    for nb in 0..=4usize {
        for nq in [1usize, 3, 4] {
            for se in [Elem::F32, Elem::BF16] {
                let rows = 5usize;
                let stack = values(nb as u64 * 31 + 1, (nb * rows * d).max(1), se, 1.0);
                let part = values(nb as u64 * 31 + 2, rows * d, se, 1.0);
                let q = values(nq as u64 * 7 + 3, nq * d, Elem::F32, 0.5);
                let (sv, pv, qv) = (upload(se, &stack), upload(se, &part), upload(Elem::F32, &q));
                let out = zeros(Elem::F32, rows * nq * d);
                run(|b| {
                    ops()
                        .depth_attn(
                            b,
                            &sv,
                            nb as u32,
                            &pv,
                            rows as u32,
                            d as u32,
                            &qv,
                            nq as u32,
                            scale,
                            &out,
                        )
                        .unwrap()
                });
                let want = depth_ref(
                    &f64s(&stack),
                    nb,
                    &f64s(&part),
                    rows,
                    d,
                    &f64s(&q),
                    nq,
                    f64::from(scale),
                );
                let r = rel_rms(&read_f32(&out), &want);
                worst = worst.max(r);
                assert!(r <= BAR, "depth nb {nb} nq {nq} {se:?}: {r:e}");
                // Row 3 alone gives the same bytes as row 3 of five.
                if nb > 0 {
                    let one = |v: &[f32], blocks: usize| -> Vec<f32> {
                        (0..blocks)
                            .flat_map(|b| v[(b * rows + 3) * d..(b * rows + 4) * d].to_vec())
                            .collect()
                    };
                    let s1 = upload(se, &one(&stack, nb));
                    let p1 = upload(se, &part[3 * d..4 * d]);
                    let o1 = zeros(Elem::F32, nq * d);
                    run(|b| {
                        ops()
                            .depth_attn(
                                b, &s1, nb as u32, &p1, 1, d as u32, &qv, nq as u32, scale, &o1,
                            )
                            .unwrap()
                    });
                    let all = read_bytes(&out);
                    assert_eq!(
                        read_bytes(&o1),
                        all[3 * nq * d * 4..4 * nq * d * 4],
                        "depth row 3 of 5"
                    );
                }
            }
        }
    }
    eprintln!("depth attention: worst relative RMS {worst:.2e}");
}

#[test]
fn depth_attention_refuses_bad_shapes() {
    let v = zeros(Elem::F32, 64);
    let q = zeros(Elem::F32, 5 * 16);
    let out = zeros(Elem::F32, 5 * 16);
    run(|b| {
        assert!(
            ops()
                .depth_attn(b, &v, 5, &v, 1, 16, &q, 1, 1.0, &out)
                .is_err()
        );
        assert!(
            ops()
                .depth_attn(b, &v, 0, &v, 1, 16, &q, 5, 1.0, &out)
                .is_err()
        );
    });
}

#[test]
fn softcap_matches_fp64() {
    for (cap, scale) in [(30.0f32, 60.0f32), (4.0, 8.0), (25.0, 3.0)] {
        for xe in [Elem::F32, Elem::BF16] {
            let n = 70_001;
            let x = values(cap as u64, n, xe, scale);
            let xv = upload(xe, &x);
            for oe in [Elem::F32, Elem::BF16] {
                let out = zeros(oe, n);
                run(|b| ops().softcap(b, &xv, cap, &out).unwrap());
                let want: Vec<f64> = x
                    .iter()
                    .map(|&v| (f64::from(v) / f64::from(cap)).tanh() * f64::from(cap))
                    .collect();
                let got = read_f32(&out);
                let bar = if oe == Elem::F32 { BAR } else { 4e-3 };
                let r = rel_rms(&got, &want);
                assert!(r <= bar, "softcap {cap} {xe:?}->{oe:?}: {r:e}");
                assert!(
                    got.iter().all(|v| v.abs() <= cap),
                    "softcap stays inside ±cap"
                );
            }
        }
    }
}

/// FP64 clip of one head.
fn clip_ref(v: &[f64], s: Option<&[f64]>, t: f64, mult: f64) -> Vec<f64> {
    let u: Vec<f64> = match s {
        Some(s) => v.iter().zip(s).map(|(a, b)| a * b).collect(),
        None => v.to_vec(),
    };
    let n = u.iter().map(|a| a * a).sum::<f64>().sqrt();
    let f = (t / (n + 1e-6)).min(1.0);
    u.iter().map(|a| a * f * mult).collect()
}

#[test]
fn l2_clip_matches_fp64_scaled_plain_and_with_row_factor() {
    for (heads, hd, t) in [
        (24usize, 128usize, 22.627f32),
        (8, 128, 22.627),
        (24, 16, 8.0),
        (6, 16, 3.0),
    ] {
        for scaled in [false, true] {
            for with_mult in [false, true] {
                let rows = 7usize;
                let n = rows * heads * hd;
                // Wide enough that some heads clip and some do not.
                let mut x = values(hd as u64 + heads as u64, n, Elem::F32, 2.5);
                for (i, v) in x.iter_mut().enumerate() {
                    *v *= [0.1f32, 0.3, 0.8, 1.4][(i / hd) % 4];
                }
                let s = values(99, heads * hd, Elem::BF16, 1.0);
                let m: Vec<f32> = (0..rows).map(|r| 1.0 + 0.03 * r as f32).collect();
                let (xv, sv, mv) = (
                    upload(Elem::F32, &x),
                    upload(Elem::BF16, &s),
                    upload(Elem::F32, &m),
                );
                let out = zeros(Elem::F32, n);
                run(|b| {
                    ops()
                        .l2_clip(
                            b,
                            &xv,
                            rows as u32,
                            heads as u32,
                            hd as u32,
                            scaled.then_some(&sv),
                            t,
                            with_mult.then_some(&mv),
                            &out,
                        )
                        .unwrap()
                });
                let (xf, sf) = (f64s(&x), f64s(&s));
                let mut want = Vec::with_capacity(n);
                let mut clipped = 0;
                for r in 0..rows {
                    for h in 0..heads {
                        let v = &xf[(r * heads + h) * hd..(r * heads + h + 1) * hd];
                        let sc = scaled.then(|| &sf[h * hd..(h + 1) * hd]);
                        let mult = if with_mult { f64::from(m[r]) } else { 1.0 };
                        let c = clip_ref(v, sc, f64::from(t), mult);
                        let un = clip_ref(v, sc, f64::MAX, mult);
                        if c != un {
                            clipped += 1;
                        }
                        want.extend(c);
                    }
                }
                assert!(
                    clipped > 0 && clipped < rows * heads,
                    "both cases present: {clipped}"
                );
                let r = rel_rms(&read_f32(&out), &want);
                assert!(
                    r <= BAR,
                    "l2 clip h{heads} d{hd} scaled {scaled} mult {with_mult}: {r:e}"
                );
                // One row alone: the same bytes.
                let x1 = upload(Elem::F32, &x[5 * heads * hd..6 * heads * hd]);
                let m1 = upload(Elem::F32, &m[5..6]);
                let o1 = zeros(Elem::F32, heads * hd);
                run(|b| {
                    ops()
                        .l2_clip(
                            b,
                            &x1,
                            1,
                            heads as u32,
                            hd as u32,
                            scaled.then_some(&sv),
                            t,
                            with_mult.then_some(&m1),
                            &o1,
                        )
                        .unwrap()
                });
                assert_eq!(
                    read_bytes(&o1),
                    read_bytes(&out)[5 * heads * hd * 4..6 * heads * hd * 4]
                );
            }
        }
    }
}

#[test]
fn topk_vocab_strided_matches_cpu_and_argmax_across_201k() {
    let rows = 4usize;
    let stride = 201_088usize;
    let n = 200_058usize;
    let k = 32usize;
    let mut x = values(777, rows * stride, Elem::F32, 8.0);
    // Put huge poison values in the padded tail `n..stride` and inject ties / NaN / -inf inside `0..n`.
    for r in 0..rows {
        let base = r * stride;
        for c in n..stride {
            x[base + c] = 1.0e9;
        }
        x[base + 13] = f32::NAN;
        x[base + 29] = f32::NEG_INFINITY;
        x[base + 5000] = 42.5;
        x[base + 150_000] = 42.5;
        x[base + 199_999] = 99.0 + r as f32;
    }

    let xv = upload(Elem::F32, &x);
    let ids = zeros(Elem::U32, rows * k);
    let vals = zeros(Elem::F32, rows * k);
    run(|b| {
        ops()
            .topk_vocab(
                b,
                &xv,
                rows as u32,
                stride as u32,
                n as u32,
                k as u32,
                &ids,
                &vals,
            )
            .unwrap()
    });
    let got_ids = gpu_rt::elem::host::bytes_u32(&read_bytes(&ids));
    let got_vals = read_f32(&vals);

    for r in 0..rows {
        let row_slice = &x[r * stride..r * stride + n];
        let want_am = ops::cpu::argmax(row_slice, 1, n)[0];
        assert_eq!(got_ids[r * k], want_am, "row {r} argmax");
        let mut ord: Vec<(u32, u32, f32)> = row_slice
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .map(|(i, &v)| {
                let b = (if v == 0.0 { 0.0f32 } else { v }).to_bits();
                let key = if (b & 0x8000_0000) != 0 {
                    !b
                } else {
                    b | 0x8000_0000
                };
                (key, i as u32, v)
            })
            .collect();
        ord.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for rank in 0..k {
            assert_eq!(got_ids[r * k + rank], ord[rank].1, "row {r} rank {rank} id");
            assert_eq!(
                got_vals[r * k + rank].to_bits(),
                ord[rank].2.to_bits(),
                "row {r} rank {rank} val"
            );
        }
    }
}

#[test]
fn topk_vocab_with_stats_matches_fp64_oracle_at_201k_k64_and_edges() {
    // 1. Full Inkling-2 vocab width (V = 200,960, padded stride = 201,088) at K = 64 with ties,
    // NaN, -inf, peaked LLM rows, flat rows, and stride-tail poison values.
    let rows = 5usize;
    let stride = 201_088usize;
    let n = 200_960usize;
    let k = 64usize;
    let mut x = values(913, rows * stride, Elem::F32, 4.0);
    for r in 0..rows {
        let base = r * stride;
        for c in n..stride {
            x[base + c] = 1.0e9;
        }
        x[base + 7] = f32::NAN;
        x[base + 19] = f32::NEG_INFINITY;
        x[base + 4095] = 0.0;
        x[base + 4096] = -0.0;
    }
    // Row 0: peaked realistic LLM logits + ties across chunk boundaries.
    for j in 0..80 {
        x[j * 173 + 3] = 22.0 - (j as f32) * 0.25;
    }
    x[12_345] = 22.0;
    x[180_000] = 22.0;
    // Row 1: monotone increasing logits (stress online/block max tracking).
    for c in 0..n {
        x[stride + c] = -20.0 + (c as f32) * (30.0 / n as f32);
    }
    // Row 2: all NaN / -inf (no finite values -> stats = [-inf, 0.0, 0.0]).
    for c in 0..n {
        x[2 * stride + c] = if c % 3 == 0 {
            f32::NAN
        } else {
            f32::NEG_INFINITY
        };
    }
    // Row 3: contains +inf -> stats = [+inf, +inf, +inf].
    x[3 * stride + 50_000] = f32::INFINITY;
    // Row 4: extreme dynamic range (-f32::MAX .. +f32::MAX).
    x[4 * stride + 10] = f32::MAX;
    x[4 * stride + 20] = -f32::MAX;
    x[4 * stride + 30] = f32::MAX;

    let xv = upload(Elem::F32, &x);
    let ids = zeros(Elem::U32, rows * k);
    let vals = zeros(Elem::F32, rows * k);
    let stats = zeros(Elem::F32, rows * 3);
    run(|b| {
        ops()
            .topk_vocab_with_stats(
                b,
                &xv,
                rows as u32,
                stride as u32,
                n as u32,
                k as u32,
                &ids,
                &vals,
                &stats,
            )
            .unwrap()
    });
    let got_ids = gpu_rt::elem::host::bytes_u32(&read_bytes(&ids));
    let got_vals = read_f32(&vals);
    let got_stats = read_f32(&stats);
    let (want_ids, want_vals, want_stats) = ops::cpu::topk_vocab_stats(&x, rows, stride, n, k);

    assert_eq!(got_ids, want_ids, "V=200960 K=64 ids mismatch");
    for i in 0..want_vals.len() {
        if want_vals[i].is_nan() {
            assert!(got_vals[i].is_nan(), "idx {i} expected NaN");
        } else {
            assert_eq!(
                got_vals[i].to_bits(),
                want_vals[i].to_bits(),
                "idx {i} val bits mismatch"
            );
        }
    }
    for r in 0..rows {
        let gm = got_stats[r * 3];
        let gl1 = got_stats[r * 3 + 1];
        let gl2 = got_stats[r * 3 + 2];
        let [wm, wl1, wl2] = want_stats[r];
        assert_eq!(gm.to_bits(), wm.to_bits(), "row {r} max_logit mismatch");
        if wl1.is_infinite() {
            assert!(gl1.is_infinite() && gl1 > 0.0, "row {r} l1 expected +inf");
            assert!(gl2.is_infinite() && gl2 > 0.0, "row {r} l2 expected +inf");
        } else if wl1 == 0.0 {
            assert_eq!(gl1, 0.0, "row {r} l1 expected 0");
            assert_eq!(gl2, 0.0, "row {r} l2 expected 0");
        } else {
            let rel1 = ((gl1 as f64) - (wl1 as f64)).abs() / (wl1 as f64);
            let rel2 = ((gl2 as f64) - (wl2 as f64)).abs() / (wl2 as f64);
            assert!(
                rel1 <= 1e-5,
                "row {r} l1 rel error {rel1:.3e} > 1e-5 (got={gl1} want={wl1})"
            );
            assert!(
                rel2 <= 1e-5,
                "row {r} l2 rel error {rel2:.3e} > 1e-5 (got={gl2} want={wl2})"
            );
        }
    }

    // 2. Sweep smaller K values (1, 4, 15, 16, 17, 32, 64) and partial stretch widths.
    for &(n_sub, k_sub) in &[
        (17usize, 1usize),
        (17, 16),
        (17, 17),
        (4095, 64),
        (4096, 64),
        (4097, 64),
        (9000, 8),
        (9000, 32),
        (9000, 64),
    ] {
        let rows_s = 2usize;
        let xs = values(
            1200 + n_sub as u64 + k_sub as u64,
            rows_s * n_sub,
            Elem::F32,
            6.0,
        );
        let xsv = upload(Elem::F32, &xs);
        let idv = zeros(Elem::U32, rows_s * k_sub);
        let valv = zeros(Elem::F32, rows_s * k_sub);
        let stv = zeros(Elem::F32, rows_s * 3);
        run(|b| {
            ops()
                .topk_vocab_with_stats(
                    b,
                    &xsv,
                    rows_s as u32,
                    n_sub as u32,
                    n_sub as u32,
                    k_sub as u32,
                    &idv,
                    &valv,
                    &stv,
                )
                .unwrap()
        });
        let g_ids = gpu_rt::elem::host::bytes_u32(&read_bytes(&idv));
        let g_vals = read_f32(&valv);
        let g_stats = read_f32(&stv);
        let (w_ids, w_vals, w_stats) = ops::cpu::topk_vocab_stats(&xs, rows_s, n_sub, n_sub, k_sub);
        assert_eq!(g_ids, w_ids, "n={n_sub} k={k_sub} ids");
        for i in 0..w_vals.len() {
            assert_eq!(
                g_vals[i].to_bits(),
                w_vals[i].to_bits(),
                "n={n_sub} k={k_sub} val[{i}]"
            );
        }
        for r in 0..rows_s {
            assert_eq!(g_stats[r * 3].to_bits(), w_stats[r][0].to_bits());
            let rel1 = ((g_stats[r * 3 + 1] as f64) - (w_stats[r][1] as f64)).abs()
                / (w_stats[r][1] as f64);
            let rel2 = ((g_stats[r * 3 + 2] as f64) - (w_stats[r][2] as f64)).abs()
                / (w_stats[r][2] as f64);
            assert!(rel1 <= 1e-5, "n={n_sub} k={k_sub} r={r} rel1={rel1:.3e}");
            assert!(rel2 <= 1e-5, "n={n_sub} k={k_sub} r={r} rel2={rel2:.3e}");
        }
    }
}
