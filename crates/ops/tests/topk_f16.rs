//! Exact 0-ULP parity tests for `Elem::F16` inputs to `ops::topk_vocab` and
//! `ops::topk_vocab_with_stats` against promoted `Elem::F32` inputs and the FP64 CPU oracle.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem};
use ops::OpsError;

fn run_topk_stats(
    elem: Elem,
    x_f32: &[f32],
    rows: usize,
    stride: usize,
    n: usize,
    k: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let xv = upload(elem, x_f32);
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
    (read_u32(&ids), read_f32(&vals), read_f32(&stats))
}

fn assert_0ulp_f16_vs_promoted_f32(
    label: &str,
    x_raw: &[f32],
    rows: usize,
    stride: usize,
    n: usize,
    k: usize,
) {
    // Round through IEEE-754 binary16 on host so promoted_f32 is the exact value seen by F16 loads.
    let f16_bytes = host::encode_f32(Elem::F16, x_raw);
    let promoted = host::decode_f32(Elem::F16, &f16_bytes);

    let (ids_f16, vals_f16, stats_f16) = run_topk_stats(Elem::F16, x_raw, rows, stride, n, k);
    let (ids_f32, vals_f32, stats_f32) = run_topk_stats(Elem::F32, &promoted, rows, stride, n, k);

    assert_eq!(
        ids_f16, ids_f32,
        "{label}: topk ids differ (F16 vs promoted F32)"
    );
    for i in 0..vals_f16.len() {
        if vals_f32[i].is_nan() {
            assert!(
                vals_f16[i].is_nan(),
                "{label}: vals[{i}] expected NaN, got {}",
                vals_f16[i]
            );
        } else {
            assert_eq!(
                vals_f16[i].to_bits(),
                vals_f32[i].to_bits(),
                "{label}: vals[{i}] bits mismatch ({} vs {})",
                vals_f16[i],
                vals_f32[i]
            );
        }
    }
    for i in 0..stats_f16.len() {
        if stats_f32[i].is_nan() {
            assert!(
                stats_f16[i].is_nan(),
                "{label}: stats[{i}] expected NaN, got {}",
                stats_f16[i]
            );
        } else {
            assert_eq!(
                stats_f16[i].to_bits(),
                stats_f32[i].to_bits(),
                "{label}: stats[{i}] bits mismatch ({} vs {})",
                stats_f16[i],
                stats_f32[i]
            );
        }
    }

    // Also verify against the FP64 host oracle on the promoted F16 values.
    let (want_ids, want_vals, want_stats) =
        ops::cpu::topk_vocab_stats(&promoted, rows, stride, n, k);
    assert_eq!(ids_f16, want_ids, "{label}: ids vs CPU oracle");
    for i in 0..want_vals.len() {
        if want_vals[i].is_nan() {
            assert!(
                vals_f16[i].is_nan(),
                "{label}: oracle vals[{i}] expected NaN"
            );
        } else {
            assert_eq!(
                vals_f16[i].to_bits(),
                want_vals[i].to_bits(),
                "{label}: oracle vals[{i}] bits mismatch"
            );
        }
    }
    for r in 0..rows {
        let gm = stats_f16[r * 3];
        let gl1 = stats_f16[r * 3 + 1];
        let gl2 = stats_f16[r * 3 + 2];
        let [wm, wl1, wl2] = want_stats[r];
        assert_eq!(
            gm.to_bits(),
            wm.to_bits(),
            "{label}: row {r} max_logit vs oracle"
        );
        if wl1.is_infinite() {
            assert!(gl1.is_infinite() && gl1 > 0.0, "{label}: row {r} l1 +inf");
            assert!(gl2.is_infinite() && gl2 > 0.0, "{label}: row {r} l2 +inf");
        } else if wl1 == 0.0 {
            assert_eq!(gl1, 0.0, "{label}: row {r} l1 zero");
            assert_eq!(gl2, 0.0, "{label}: row {r} l2 zero");
        } else {
            let rel1 = ((gl1 as f64) - (wl1 as f64)).abs() / (wl1 as f64);
            let rel2 = ((gl2 as f64) - (wl2 as f64)).abs() / (wl2 as f64);
            assert!(rel1 <= 1e-4, "{label}: row {r} l1 rel err {rel1:e}");
            assert!(rel2 <= 1e-4, "{label}: row {r} l2 rel err {rel2:e}");
        }
    }
}

#[test]
fn topk_vocab_f16_0ulp_parity_at_inkling_and_qwen4_vocab_with_edges() {
    // 1. Inkling-2 vocab (V = 200,058, padded stride = 201,088) with K = 64 and all edge rows.
    let rows = 6usize;
    let stride = 201_088usize;
    let n = 200_058usize;
    let k = 64usize;
    let mut x = values(1337, rows * stride, Elem::F16, 6.0);
    // Clamp realistic rows into softcap range [-30, 30] and poison padded tail `n..stride`.
    for v in &mut x {
        *v = (*v / 30.0).tanh() * 30.0;
    }
    for r in 0..rows {
        let base = r * stride;
        for c in n..stride {
            x[base + c] = f32::INFINITY;
        }
    }
    // Row 0: peaked softcapped logits + multi-chunk ties + NaN + -Inf + signed zeros.
    for j in 0..80 {
        x[j * 197 + 5] = 24.0 - (j as f32) * 0.25;
    }
    x[4_095] = 24.0;
    x[4_096] = 24.0;
    x[150_000] = 24.0;
    x[17] = f32::NAN;
    x[31] = f32::NEG_INFINITY;
    x[1024] = -0.0;
    x[1025] = 0.0;

    // Row 1: -0.0 / +0.0 ties everywhere (lowest index wins; -0.0 sign bit preserved).
    for c in 0..n {
        x[stride + c] = if c % 2 == 0 { -0.0 } else { 0.0 };
    }

    // Row 2: all NaN / -Inf (empty finite set -> stats = [-inf, 0.0, 0.0]).
    for c in 0..n {
        x[2 * stride + c] = if c % 3 == 0 {
            f32::NAN
        } else {
            f32::NEG_INFINITY
        };
    }

    // Row 3: all NaN (no non-NaN entries -> all ids = u32::MAX, vals = NaN, stats = [-inf, 0, 0]).
    for c in 0..n {
        x[3 * stride + c] = f32::NAN;
    }

    // Row 4: +Inf present across multiple parts -> stats = [+inf, +inf, +inf], lowest index first.
    x[4 * stride + 50_000] = f32::INFINITY;
    x[4 * stride + 12_345] = f32::INFINITY;

    // Row 5: max finite F16 (±65504.0) + F16 subnormals + negative values.
    x[5 * stride + 10] = 65_504.0;
    x[5 * stride + 20] = -65_504.0;
    x[5 * stride + 30] = 65_504.0;
    x[5 * stride + 40] = 5.960_464_5e-8; // smallest positive F16 subnormal (2^-24)
    x[5 * stride + 41] = -5.960_464_5e-8;

    assert_0ulp_f16_vs_promoted_f32("inkling-200k-k64", &x, rows, stride, n, k);

    // 2. Qwen4 full vocab width (V = 248,320, unpadded stride = 248,320) at rows = 4, K = 64.
    let q_rows = 4usize;
    let q_n = 248_320usize;
    let mut qx = values(2026, q_rows * q_n, Elem::F16, 4.0);
    for r in 0..q_rows {
        let base = r * q_n;
        qx[base + 11] = 18.5;
        qx[base + 248_319] = 18.5;
        qx[base + 99_999] = f32::NAN;
        qx[base + 123_456] = 25.0 + (r as f32) * 0.5;
    }
    assert_0ulp_f16_vs_promoted_f32("qwen4-248k-k64", &qx, q_rows, q_n, q_n, 64);
}

#[test]
fn topk_vocab_f16_boundary_shapes_and_convenience_wrapper() {
    for &(n, stride, k, rows) in &[
        (1usize, 1usize, 1usize, 2usize),
        (64, 64, 64, 3),
        (128, 160, 16, 4),
        (4096, 4096, 32, 2),
        (4097, 4224, 64, 3),
    ] {
        let mut x = values((n * 31 + k) as u64, rows * stride, Elem::F16, 5.0);
        for r in 0..rows {
            let base = r * stride;
            for c in n..stride {
                x[base + c] = 65_504.0;
            }
            if n > 2 {
                x[base + 1] = 15.0;
                x[base + n - 1] = 15.0;
            }
        }
        let label = format!("n={n}_s={stride}_k={k}_r={rows}");
        assert_0ulp_f16_vs_promoted_f32(&label, &x, rows, stride, n, k);

        // Also check `topk_vocab` (no stats out) accepts F16 and matches `topk_vocab_with_stats`.
        let xv = upload(Elem::F16, &x);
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
        let (want_ids, want_vals, _) = run_topk_stats(Elem::F16, &x, rows, stride, n, k);
        assert_eq!(read_u32(&ids), want_ids, "{label}: topk_vocab ids");
        let got_vals = read_f32(&vals);
        for i in 0..got_vals.len() {
            assert_eq!(
                got_vals[i].to_bits(),
                want_vals[i].to_bits(),
                "{label}: topk_vocab vals[{i}]"
            );
        }
    }
}

#[test]
fn topk_vocab_rejects_bf16_input() {
    let x = upload(Elem::BF16, &[1.0f32; 64]);
    let ids = zeros(Elem::U32, 8);
    let vals = zeros(Elem::F32, 8);
    let stats = zeros(Elem::F32, 3);
    let mut batch = backend().begin();
    let err = ops()
        .topk_vocab_with_stats(&mut batch, &x, 1, 64, 64, 8, &ids, &vals, &stats)
        .unwrap_err();
    match err {
        OpsError::BadType {
            what: "x",
            elem: Elem::BF16,
        } => {}
        other => panic!("expected BadType(x, BF16), got {other:?}"),
    }
}
