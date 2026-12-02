//! Metal vs CPU twin parity tests for `q8_g64` (8-bit group-64 affine linear & embedding)
//! and `bidir_attn` (tiled bidirectional GQA FlashAttention with full/sliding window & padding).

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::{Backend, Elem};
use ops::bidir_attn::{BidirAttnParams, bidir_attn_cpu};
use ops::q8_g64::{
    PackedQ8G64, Q8G64Weight, dequant_q8_g64_cpu, embed_q8_g64_cpu, linear_q8_g64_cpu,
    pack_q8_g64_cpu,
};

fn upload_q8(packed: &PackedQ8G64) -> Q8G64Weight<B> {
    Q8G64Weight {
        weight: upload_u32(&packed.weight),
        scales: upload(packed.param_elem, &packed.scales),
        biases: upload(packed.param_elem, &packed.biases),
        out_features: packed.out_features as u32,
        in_features: packed.in_features as u32,
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
        worst = worst.max((x - y).abs());
    }
    worst
}

#[test]
fn q8_g64_pack_roundtrip_and_constant_group() {
    let n = 4usize;
    let k = 128usize;
    let mut w = values(101, n * k, Elem::F32, 0.5);
    // Force row 2, group 1 to a constant value to test zero-span handling.
    for v in &mut w[2 * k + 64..2 * k + 128] {
        *v = -0.375;
    }

    for param_elem in [Elem::F32, Elem::BF16] {
        let packed = pack_q8_g64_cpu(&w, n, k, param_elem);
        let dq = dequant_q8_g64_cpu(&packed.weight, &packed.scales, &packed.biases, n, k);
        let tol = match param_elem {
            Elem::F32 => 1.5e-2,
            Elem::BF16 => 3.0e-2,
            _ => unreachable!(),
        };
        let err = max_abs_diff(&w, &dq);
        assert!(err < tol, "roundtrip {param_elem:?}: max_abs {err:e}");
        // Constant group must reconstruct accurately.
        for &v in &dq[2 * k + 64..2 * k + 128] {
            assert!((v - (-0.375)).abs() < 1e-6, "constant group got {v}");
        }
    }
}

#[test]
fn q8_g64_linear_metal_matches_cpu_twin() {
    // Cover M=1 (GEMV), M=17 (batched GEMM), K=64/512/2048, N=64/512/768,
    // plus non-multiple-of-4 N=67 to verify output tail handling.
    let shapes = [
        (1usize, 64usize, 64usize),
        (17, 64, 67),
        (1, 512, 512),
        (17, 512, 768),
        (1, 2048, 512),
        (17, 2048, 768),
    ];

    let mut worst_f32 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for (si, &(m, k, n)) in shapes.iter().enumerate() {
        let w_dense = values(1000 + si as u64, n * k, Elem::F32, 0.05);
        for param_elem in [Elem::F32, Elem::BF16] {
            let packed = pack_q8_g64_cpu(&w_dense, n, k, param_elem);
            let qw = upload_q8(&packed);
            let w_dq = dequant_q8_g64_cpu(&packed.weight, &packed.scales, &packed.biases, n, k);

            for x_elem in [Elem::F32, Elem::BF16] {
                let x = values(2000 + si as u64, m * k, x_elem, 1.0);
                let xv = upload(x_elem, &x);

                for y_elem in [Elem::F32, Elem::BF16] {
                    let yv = zeros(y_elem, m * n);
                    run(|b| ops().linear_q8_g64(b, &qw, &xv, m as u32, &yv).unwrap());
                    let got = read_f32(&yv);
                    let twin = linear_q8_g64_cpu(
                        &packed.weight,
                        &packed.scales,
                        &packed.biases,
                        n,
                        k,
                        &x,
                        m,
                        y_elem,
                    );
                    let err = max_abs_diff(&got, &twin);
                    let bar = if y_elem == Elem::F32 { 1e-4 } else { 1e-3 };
                    assert!(
                        err < bar,
                        "linear_q8_g64 M={m} K={k} N={n} param={param_elem:?} x={x_elem:?} y={y_elem:?}: max_abs {err:e} >= {bar:e}"
                    );
                    if y_elem == Elem::F32 {
                        worst_f32 = worst_f32.max(err);
                        // Also verify against independent f64 dot product of dequantized weights.
                        for r in 0..m {
                            for o in 0..n {
                                let mut s64 = 0.0f64;
                                for c in 0..k {
                                    s64 += f64::from(w_dq[o * k + c]) * f64::from(x[r * k + c]);
                                }
                                let ref_err = (f64::from(got[r * n + o]) - s64).abs();
                                assert!(
                                    ref_err < 1e-4,
                                    "f64 ref mismatch M={m} K={k} N={n} ({r},{o}): {ref_err:e}"
                                );
                            }
                        }
                    } else {
                        worst_bf16 = worst_bf16.max(err);
                    }
                }
            }
        }
    }
    println!("q8_g64 linear worst max_abs: f32={worst_f32:e}, bf16={worst_bf16:e}");
}

#[test]
fn q8_g64_linear_row_is_batch_invariant() {
    let (k, n) = (512usize, 384usize);
    let w_dense = values(3001, n * k, Elem::F32, 0.05);
    let packed = pack_q8_g64_cpu(&w_dense, n, k, Elem::BF16);
    let qw = upload_q8(&packed);
    let max_m = 19usize;
    let x = values(3002, max_m * k, Elem::BF16, 1.0);
    let xv = upload(Elem::BF16, &x);

    let full = zeros(Elem::BF16, max_m * n);
    run(|b| {
        ops()
            .linear_q8_g64(b, &qw, &xv, max_m as u32, &full)
            .unwrap()
    });
    let full_bytes = read_bytes(&full);
    let row_bytes = n * 2;

    for m in [1usize, 2, 3, 4, 5, 8, 9, 17] {
        let y = zeros(Elem::BF16, m * n);
        run(|b| {
            ops()
                .linear_q8_g64(b, &qw, &xv.slice(0, (m * k) as u64), m as u32, &y)
                .unwrap()
        });
        assert_eq!(read_bytes(&y), full_bytes[..m * row_bytes], "M={m}");
    }
}

#[test]
fn q8_g64_embed_metal_matches_cpu_twin() {
    let vocab = 128usize;
    for dim in [64usize, 512usize] {
        let table_dense = values(4000 + dim as u64, vocab * dim, Elem::F32, 0.25);
        // Include valid ids, repeated ids, boundary id, and out-of-range id (>= vocab -> zeros).
        let ids: Vec<u32> = vec![0, 17, 127, 5, 17, 128, 9999, 63];
        let ids_v = upload_u32(&ids);

        for param_elem in [Elem::F32, Elem::BF16] {
            let packed = pack_q8_g64_cpu(&table_dense, vocab, dim, param_elem);
            let qt = upload_q8(&packed);

            for out_elem in [Elem::F32, Elem::BF16] {
                let out_v = zeros(out_elem, ids.len() * dim);
                run(|b| ops().embed_q8_g64(b, &qt, &ids_v, &out_v).unwrap());
                let got = read_f32(&out_v);
                let twin = embed_q8_g64_cpu(
                    &packed.weight,
                    &packed.scales,
                    &packed.biases,
                    vocab,
                    dim,
                    &ids,
                    out_elem,
                );
                let err = max_abs_diff(&got, &twin);
                let bar = if out_elem == Elem::F32 { 1e-4 } else { 1e-3 };
                assert!(
                    err < bar,
                    "embed_q8_g64 D={dim} param={param_elem:?} out={out_elem:?}: max_abs {err:e}"
                );
                // Verify exact zero rows for out-of-range ids (positions 5 and 6).
                for row in [5usize, 6] {
                    assert!(
                        got[row * dim..(row + 1) * dim].iter().all(|&v| v == 0.0),
                        "OOB id row {row} was not zero"
                    );
                }
            }
        }
    }
}

#[test]
fn q8_g64_refusals() {
    let b = backend();
    let mut batch = b.begin();
    // K not a multiple of 64.
    let bad_w = Q8G64Weight {
        weight: zeros(Elem::U32, 8 * 8),
        scales: zeros(Elem::BF16, 8),
        biases: zeros(Elem::BF16, 8),
        out_features: 8,
        in_features: 32,
    };
    let x = zeros(Elem::BF16, 32);
    let y = zeros(Elem::BF16, 8);
    assert!(ops().linear_q8_g64(&mut batch, &bad_w, &x, 1, &y).is_err());

    // Valid weight, zero rows.
    let good_w = Q8G64Weight {
        weight: zeros(Elem::U32, 8 * 16),
        scales: zeros(Elem::BF16, 8),
        biases: zeros(Elem::BF16, 8),
        out_features: 8,
        in_features: 64,
    };
    let x64 = zeros(Elem::BF16, 64);
    assert!(
        ops()
            .linear_q8_g64(&mut batch, &good_w, &x64, 0, &y)
            .is_err()
    );

    // Unsupported scale dtype (F16).
    let bad_scale = Q8G64Weight {
        weight: zeros(Elem::U32, 8 * 16),
        scales: zeros(Elem::F16, 8),
        biases: zeros(Elem::BF16, 8),
        out_features: 8,
        in_features: 64,
    };
    assert!(
        ops()
            .linear_q8_g64(&mut batch, &bad_scale, &x64, 1, &y)
            .is_err()
    );
}

#[test]
fn bidir_attn_heads_dims_windows_and_padding_match_cpu_twin() {
    struct Case {
        name: &'static str,
        batch: u32,
        seq_len: u32,
        hq: u32,
        hkv: u32,
        hd: u32,
        window: Option<u32>,
        seq_lens: Vec<u32>,
    }

    let cases = vec![
        // Kokoro ALBERT / Vision: 12Q/12KV, head_dim=64, full + multi-batch padding
        Case {
            name: "12q12kv_d64_full_pad",
            batch: 2,
            seq_len: 24,
            hq: 12,
            hkv: 12,
            hd: 64,
            window: None,
            seq_lens: vec![5, 19],
        },
        Case {
            name: "12q12kv_d64_win4_pad",
            batch: 2,
            seq_len: 24,
            hq: 12,
            hkv: 12,
            hd: 64,
            window: Some(4),
            seq_lens: vec![5, 19],
        },
        // Parakeet / Audio: 8Q/8KV, head_dim=128, full + sliding window r=32
        Case {
            name: "8q8kv_d128_full",
            batch: 2,
            seq_len: 40,
            hq: 8,
            hkv: 8,
            hd: 128,
            window: None,
            seq_lens: vec![13, 40],
        },
        Case {
            name: "8q8kv_d128_win32",
            batch: 2,
            seq_len: 45,
            hq: 8,
            hkv: 8,
            hd: 128,
            window: Some(32),
            seq_lens: vec![5, 45],
        },
        // EmbeddingGemma 2 sliding layers: 4Q/2KV, head_dim=256
        Case {
            name: "4q2kv_d256_full_pad",
            batch: 2,
            seq_len: 24,
            hq: 4,
            hkv: 2,
            hd: 256,
            window: None,
            seq_lens: vec![5, 19],
        },
        Case {
            name: "4q2kv_d256_win4_pad",
            batch: 2,
            seq_len: 24,
            hq: 4,
            hkv: 2,
            hd: 256,
            window: Some(4),
            seq_lens: vec![5, 19],
        },
        Case {
            name: "4q2kv_d256_win32",
            batch: 1,
            seq_len: 70,
            hq: 4,
            hkv: 2,
            hd: 256,
            window: Some(32),
            seq_lens: vec![65],
        },
        // EmbeddingGemma 2 full layers: 4Q/1KV, head_dim=512
        Case {
            name: "4q1kv_d512_full_pad",
            batch: 2,
            seq_len: 24,
            hq: 4,
            hkv: 1,
            hd: 512,
            window: None,
            seq_lens: vec![5, 19],
        },
        Case {
            name: "4q1kv_d512_win4",
            batch: 2,
            seq_len: 24,
            hq: 4,
            hkv: 1,
            hd: 512,
            window: Some(4),
            seq_lens: vec![5, 19],
        },
        // Edge cases: zero-length sequence in batch, window=0 (self-only), non-pow2 head_dim=80
        Case {
            name: "zero_seq_and_win0",
            batch: 3,
            seq_len: 16,
            hq: 4,
            hkv: 2,
            hd: 80,
            window: Some(0),
            seq_lens: vec![0, 7, 16],
        },
    ];

    let mut worst_f32 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for (ci, c) in cases.iter().enumerate() {
        let params = BidirAttnParams {
            batch: c.batch,
            seq_len: c.seq_len,
            num_q_heads: c.hq,
            num_kv_heads: c.hkv,
            head_dim: c.hd,
            scale: 1.0 / (c.hd as f32).sqrt(),
            window: c.window,
        };
        let q_len = (c.batch * c.seq_len * c.hq * c.hd) as usize;
        let kv_len = (c.batch * c.seq_len * c.hkv * c.hd) as usize;
        let sl_v = upload_u32(&c.seq_lens);

        for elem in [Elem::F32, Elem::BF16] {
            let mut q = values(5000 + ci as u64 * 7, q_len, elem, 0.5);
            let mut k = values(5001 + ci as u64 * 7, kv_len, elem, 0.5);
            let mut v = values(5002 + ci as u64 * 7, kv_len, elem, 0.25);

            // Inject extreme sentinel values into padded K/V slots (j >= seq_lens[b]).
            // If masking is broken, these would completely blow up valid query outputs.
            for b in 0..c.batch as usize {
                let valid = c.seq_lens[b] as usize;
                for j in valid..c.seq_len as usize {
                    for h in 0..c.hkv as usize {
                        let base =
                            ((b * c.seq_len as usize + j) * c.hkv as usize + h) * c.hd as usize;
                        for d in 0..c.hd as usize {
                            k[base + d] = 100.0;
                            v[base + d] = 1000.0;
                        }
                    }
                    for h in 0..c.hq as usize {
                        let base =
                            ((b * c.seq_len as usize + j) * c.hq as usize + h) * c.hd as usize;
                        for d in 0..c.hd as usize {
                            q[base + d] = 50.0;
                        }
                    }
                }
            }

            let qv = upload(elem, &q);
            let kv = upload(elem, &k);
            let vv = upload(elem, &v);

            // Check both F32 output (exact FP32 parity) and BF16 output when elem==BF16.
            let out_elems: &[Elem] = if elem == Elem::F32 {
                &[Elem::F32]
            } else {
                &[Elem::F32, Elem::BF16]
            };

            for &out_elem in out_elems {
                let out_v = zeros(out_elem, q_len);
                run(|b| {
                    ops()
                        .bidir_attn(b, &qv, &kv, &vv, &sl_v, &params, &out_v)
                        .unwrap()
                });
                let got = read_f32(&out_v);
                let twin = bidir_attn_cpu(&q, &k, &v, &c.seq_lens, &params, out_elem);
                let err = max_abs_diff(&got, &twin);
                let bar = if out_elem == Elem::F32 { 1e-4 } else { 1e-3 };
                assert!(
                    err < bar,
                    "bidir_attn {} in={elem:?} out={out_elem:?}: max_abs {err:e} >= {bar:e}",
                    c.name
                );
                if out_elem == Elem::F32 {
                    worst_f32 = worst_f32.max(err);
                } else {
                    worst_bf16 = worst_bf16.max(err);
                }

                // Every padded query row (i >= seq_lens[b]) must be identically 0.0.
                for b in 0..c.batch as usize {
                    let valid = c.seq_lens[b] as usize;
                    for qi in valid..c.seq_len as usize {
                        let base = (b * c.seq_len as usize + qi) * (c.hq * c.hd) as usize;
                        let row = &got[base..base + (c.hq * c.hd) as usize];
                        assert!(
                            row.iter().all(|&x| x == 0.0),
                            "bidir_attn {} b={b} qi={qi} padded query was non-zero",
                            c.name
                        );
                    }
                }
            }
        }
    }
    println!("bidir_attn worst max_abs: f32={worst_f32:e}, bf16={worst_bf16:e}");
}

#[test]
fn bidir_attn_is_truly_bidirectional_and_stable_at_d512_long_seq() {
    // 1. Explicitly verify non-causal behavior: modifying a future token j=3 changes query i=0.
    let params = BidirAttnParams {
        batch: 1,
        seq_len: 4,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        scale: 1.0 / 8.0,
        window: None,
    };
    let q = values(7001, 4 * 4 * 64, Elem::F32, 0.5);
    let k = values(7002, 4 * 2 * 64, Elem::F32, 0.5);
    let v1 = values(7003, 4 * 2 * 64, Elem::F32, 0.5);
    let mut v2 = v1.clone();
    // Perturb only the last token j = 3.
    for x in &mut v2[3 * 2 * 64..4 * 2 * 64] {
        *x += 5.0;
    }
    let sl = upload_u32(&[4]);
    let (qv, kv) = (upload(Elem::F32, &q), upload(Elem::F32, &k));
    let (v1v, v2v) = (upload(Elem::F32, &v1), upload(Elem::F32, &v2));
    let (o1, o2) = (zeros(Elem::F32, q.len()), zeros(Elem::F32, q.len()));
    run(|b| {
        ops()
            .bidir_attn(b, &qv, &kv, &v1v, &sl, &params, &o1)
            .unwrap();
        ops()
            .bidir_attn(b, &qv, &kv, &v2v, &sl, &params, &o2)
            .unwrap();
    });
    let r1 = read_f32(&o1);
    let r2 = read_f32(&o2);
    let diff_pos0 = max_abs_diff(&r1[..4 * 64], &r2[..4 * 64]);
    assert!(
        diff_pos0 > 0.1,
        "query 0 did not attend to future token 3 (diff={diff_pos0:e})"
    );

    // 2. Long-sequence D=512 numerical stability stress test (large logits across 130 tokens).
    let long_params = BidirAttnParams {
        batch: 1,
        seq_len: 130,
        num_q_heads: 4,
        num_kv_heads: 1,
        head_dim: 512,
        scale: 1.0 / (512.0f32).sqrt(),
        window: None,
    };
    let q_long = values(7100, 130 * 4 * 512, Elem::F32, 2.5);
    let k_long = values(7101, 130 * 512, Elem::F32, 2.5);
    let v_long = values(7102, 130 * 512, Elem::F32, 1.0);
    let sl_long = upload_u32(&[130]);
    let out_long = zeros(Elem::F32, q_long.len());
    let (qlv, klv, vlv) = (
        upload(Elem::F32, &q_long),
        upload(Elem::F32, &k_long),
        upload(Elem::F32, &v_long),
    );
    run(|b| {
        ops()
            .bidir_attn(b, &qlv, &klv, &vlv, &sl_long, &long_params, &out_long)
            .unwrap()
    });
    let got_long = read_f32(&out_long);
    let twin_long = bidir_attn_cpu(&q_long, &k_long, &v_long, &[130], &long_params, Elem::F32);
    let err_long = max_abs_diff(&got_long, &twin_long);
    assert!(
        err_long < 1e-4,
        "D=512 T=130 online softmax max_abs {err_long:e}"
    );
}

#[test]
fn bidir_attn_refusals() {
    let b = backend();
    let mut batch = b.begin();
    // H_q not divisible by H_kv.
    let bad_gqa = BidirAttnParams {
        batch: 1,
        seq_len: 4,
        num_q_heads: 5,
        num_kv_heads: 2,
        head_dim: 64,
        scale: 0.125,
        window: None,
    };
    let q = zeros(Elem::F32, 4 * 5 * 64);
    let kv = zeros(Elem::F32, 4 * 2 * 64);
    let sl = upload_u32(&[4]);
    let out = zeros(Elem::F32, 4 * 5 * 64);
    assert!(
        ops()
            .bidir_attn(&mut batch, &q, &kv, &kv, &sl, &bad_gqa, &out)
            .is_err()
    );

    // head_dim exceeds max.
    let bad_hd = BidirAttnParams {
        batch: 1,
        seq_len: 2,
        num_q_heads: 1,
        num_kv_heads: 1,
        head_dim: 2048,
        scale: 0.1,
        window: None,
    };
    let q2 = zeros(Elem::F32, 2 * 2048);
    let out2 = zeros(Elem::F32, 2 * 2048);
    assert!(
        ops()
            .bidir_attn(&mut batch, &q2, &q2, &q2, &sl, &bad_hd, &out2)
            .is_err()
    );

    // Wrong seq_lens dtype (F32 instead of U32).
    let good = BidirAttnParams {
        batch: 1,
        seq_len: 4,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        scale: 0.125,
        window: None,
    };
    let qg = zeros(Elem::F32, 4 * 4 * 64);
    let kvg = zeros(Elem::F32, 4 * 2 * 64);
    let bad_sl = zeros(Elem::F32, 1);
    let outg = zeros(Elem::F32, 4 * 4 * 64);
    assert!(
        ops()
            .bidir_attn(&mut batch, &qg, &kvg, &kvg, &bad_sl, &good, &outg)
            .is_err()
    );
}
