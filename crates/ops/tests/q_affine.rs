//! Metal vs CPU twin parity, 0-ULP row-invariance, and q8_g64 equivalence tests for `q_affine`
//! (`bits ∈ {4, 6, 8}` × `group_size ∈ {32, 64, 128}` dense linear, embedding, and routed MoE).

#![cfg(target_os = "macos")]

mod common;

use common::*;
use gpu_rt::{Backend, Elem};
use ops::q_affine::{
    PackedQAffine, PackedQAffineMoe, QAffineBits, QAffineGroup, QAffineMoeInput, QAffineMoeWeight,
    QAffineWeight, dequant_q_affine_cpu, embed_q_affine_cpu, linear_q_affine_cpu,
    moe_linear_q_affine_cpu, pack_q_affine, pack_q_affine_moe,
};
use ops::q8_g64::{Q8G64Weight, pack_q8_g64_cpu};

fn upload_q_affine(packed: &PackedQAffine) -> QAffineWeight<B> {
    QAffineWeight {
        weight: upload_u32(&packed.weight),
        scales: upload(packed.param_elem, &packed.scales),
        biases: upload(packed.param_elem, &packed.biases),
        out_features: packed.out_features as u32,
        in_features: packed.in_features as u32,
        bits: packed.bits,
        group_size: packed.group_size,
    }
}

fn upload_q_affine_moe(packed: &PackedQAffineMoe) -> QAffineMoeWeight<B> {
    QAffineMoeWeight {
        weight: upload_u32(&packed.weight),
        scales: upload(packed.param_elem, &packed.scales),
        biases: upload(packed.param_elem, &packed.biases),
        num_experts: packed.num_experts as u32,
        out_features: packed.out_features as u32,
        in_features: packed.in_features as u32,
        bits: packed.bits,
        group_size: packed.group_size,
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

/// Independent little-endian bitstream reader for 6-bit packed words:
/// element `j ∈ 0..32` starts at bit `b = 6*j` within a 6-word (192-bit) block.
fn unpack_b6_bitstream_ref(words: &[u32], k: usize) -> Vec<u32> {
    assert!(k.is_multiple_of(32));
    assert_eq!(words.len(), (k / 32) * 6);
    let mut out = Vec::with_capacity(k);
    for blk in 0..(k / 32) {
        let w = &words[blk * 6..(blk + 1) * 6];
        for j in 0..32 {
            let bit = 6 * j;
            let wi = bit / 32;
            let shift = bit % 32;
            let mut q = (w[wi] >> shift) & 0x3F;
            if shift > 26 {
                q |= (w[wi + 1] << (32 - shift)) & 0x3F;
            }
            out.push(q);
        }
    }
    out
}

#[test]
fn q_affine_b6_bitstream_layout_exact() {
    // Pack exact integers 0..=63 across 64 elements with scale=1.0, bias=0.0 so q[j] == j.
    let n = 2usize;
    let k = 64usize;
    let mut w = vec![0.0f32; n * k];
    for j in 0..64 {
        w[j] = j as f32;
        w[k + j] = (63 - j) as f32;
    }
    let packed = pack_q_affine(&w, n, k, QAffineBits::B6, QAffineGroup::G64, Elem::F32);
    assert_eq!(packed.weight.len(), n * 12);
    assert_eq!(packed.scales, vec![1.0, 1.0]);
    assert_eq!(packed.biases, vec![0.0, 0.0]);

    // Verify packed words directly against independent bitstream formula.
    let q0 = unpack_b6_bitstream_ref(&packed.weight[0..12], k);
    let q1 = unpack_b6_bitstream_ref(&packed.weight[12..24], k);
    let expected0: Vec<u32> = (0..64).collect();
    let expected1: Vec<u32> = (0..64).rev().collect();
    assert_eq!(q0, expected0);
    assert_eq!(q1, expected1);

    // Verify dequant_q_affine_cpu (4-element 24-bit chunk unpacker) recovers exact integers.
    let dq = dequant_q_affine_cpu(
        &packed.weight,
        &packed.scales,
        &packed.biases,
        n,
        k,
        QAffineBits::B6,
        QAffineGroup::G64,
    );
    assert_eq!(dq, w);
}

#[test]
fn q_affine_b3_bitstream_layout_exact() {
    // Pack exact integers 0..=7 across 64 elements with scale=1.0, bias=0.0 so q[j] == j % 8.
    let n = 2usize;
    let k = 64usize;
    let mut w = vec![0.0f32; n * k];
    for j in 0..64 {
        w[j] = (j % 8) as f32;
        w[k + j] = (7 - (j % 8)) as f32;
    }
    let packed = pack_q_affine(&w, n, k, QAffineBits::B3, QAffineGroup::G64, Elem::F32);
    assert_eq!(packed.weight.len(), n * 6);
    assert_eq!(packed.scales, vec![1.0, 1.0]);
    assert_eq!(packed.biases, vec![0.0, 0.0]);

    // Verify independent little-endian 96-bit stream unpacking.
    for row in 0..n {
        let rw = &packed.weight[row * 6..(row + 1) * 6];
        for blk in 0..2 {
            let bw = &rw[blk * 3..(blk + 1) * 3];
            for j in 0..32 {
                let bit = 3 * j;
                let wi = bit / 32;
                let sh = bit % 32;
                let mut q = (bw[wi] >> sh) & 0x7;
                if sh > 29 {
                    q |= (bw[wi + 1] << (32 - sh)) & 0x7;
                }
                let expected = w[row * k + blk * 32 + j] as u32;
                assert_eq!(q, expected, "row={row} blk={blk} j={j}");
            }
        }
    }

    let dq = dequant_q_affine_cpu(
        &packed.weight,
        &packed.scales,
        &packed.biases,
        n,
        k,
        QAffineBits::B3,
        QAffineGroup::G64,
    );
    assert_eq!(dq, w);
}

#[test]
fn q_affine_pack_roundtrip_all_9_combos() {
    let n = 4usize;
    let k = 256usize;
    let mut w = values(101, n * k, Elem::F32, 0.5);
    // Force row 2, second half (128..256) to a constant to test zero-span handling across all group sizes.
    for v in &mut w[2 * k + 128..2 * k + 256] {
        *v = -0.375;
    }

    for bits in QAffineBits::ALL {
        for group_size in QAffineGroup::ALL {
            for param_elem in [Elem::F32, Elem::BF16] {
                let packed = pack_q_affine(&w, n, k, bits, group_size, param_elem);
                let dq = dequant_q_affine_cpu(
                    &packed.weight,
                    &packed.scales,
                    &packed.biases,
                    n,
                    k,
                    bits,
                    group_size,
                );
                let tol = match bits {
                    QAffineBits::B3 => 0.70,
                    QAffineBits::B4 => 0.35,
                    QAffineBits::B6 => 0.10,
                    QAffineBits::B8 => 0.03,
                };
                let err = max_abs_diff(&w, &dq);
                assert!(
                    err < tol,
                    "roundtrip {bits:?}/{group_size:?}/{param_elem:?}: max_abs {err:e} >= {tol:e}"
                );
                for &v in &dq[2 * k + 128..2 * k + 256] {
                    assert!(
                        (v - (-0.375)).abs() < 1e-6,
                        "constant group {bits:?}/{group_size:?} got {v}"
                    );
                }
            }
        }
    }
}

#[test]
fn q_affine_linear_all_9_combos_metal_matches_cpu_twin() {
    let mut worst_f32 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for (bi, &bits) in QAffineBits::ALL.iter().enumerate() {
        for (gi, &group_size) in QAffineGroup::ALL.iter().enumerate() {
            let g = group_size.group_size() as usize;
            // Test smallest K (= group_size) and multi-group K (= 256), plus N tail (67) and M=1/7.
            let shapes = [(1usize, g, 32usize), (7, 256, 67)];
            for (si, &(m, k, n)) in shapes.iter().enumerate() {
                let seed = 1000 + (bi * 100 + gi * 10 + si) as u64;
                let w_dense = values(seed, n * k, Elem::F32, 0.05);
                for param_elem in [Elem::F32, Elem::BF16] {
                    let packed = pack_q_affine(&w_dense, n, k, bits, group_size, param_elem);
                    let qw = upload_q_affine(&packed);
                    let w_dq = dequant_q_affine_cpu(
                        &packed.weight,
                        &packed.scales,
                        &packed.biases,
                        n,
                        k,
                        bits,
                        group_size,
                    );

                    for x_elem in [Elem::F32, Elem::BF16] {
                        let x = values(seed + 500, m * k, x_elem, 1.0);
                        let xv = upload(x_elem, &x);
                        for y_elem in [Elem::F32, Elem::BF16] {
                            let yv = zeros(y_elem, m * n);
                            run(|b| ops().linear_q_affine(b, &qw, &xv, m as u32, &yv).unwrap());
                            let got = read_f32(&yv);
                            let twin = linear_q_affine_cpu(
                                &packed.weight,
                                &packed.scales,
                                &packed.biases,
                                n,
                                k,
                                bits,
                                group_size,
                                &x,
                                m,
                                y_elem,
                            );
                            let err = max_abs_diff(&got, &twin);
                            let bar = if y_elem == Elem::F32 { 1e-4 } else { 1e-3 };
                            assert!(
                                err < bar,
                                "linear_q_affine {bits:?}/{group_size:?} M={m} K={k} N={n} param={param_elem:?} x={x_elem:?} y={y_elem:?}: max_abs {err:e}"
                            );
                            if y_elem == Elem::F32 {
                                worst_f32 = worst_f32.max(err);
                                for r in 0..m {
                                    for o in 0..n {
                                        let mut s64 = 0.0f64;
                                        for c in 0..k {
                                            s64 += f64::from(w_dq[o * k + c])
                                                * f64::from(x[r * k + c]);
                                        }
                                        let ref_err = (f64::from(got[r * n + o]) - s64).abs();
                                        assert!(
                                            ref_err < 1e-4,
                                            "f64 ref mismatch {bits:?}/{group_size:?} M={m} K={k} N={n} ({r},{o}): {ref_err:e}"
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
        }
    }
    println!("q_affine linear (9 combos) worst max_abs: f32={worst_f32:e}, bf16={worst_bf16:e}");
}

#[test]
fn q_affine_linear_qwen4_realistic_shapes() {
    // Realistic Qwen4 shapes: K in {512, 2048, 4096}, N in {1, 32, 256, 512, 2048}, M in {1, 7, 16}.
    let cases = [
        (
            1usize,
            2048usize,
            1usize,
            QAffineBits::B8,
            QAffineGroup::G64,
        ), // shared_expert_gate
        (7, 2048, 32, QAffineBits::B6, QAffineGroup::G64), // in_proj_a/b
        (16, 2048, 256, QAffineBits::B4, QAffineGroup::G64), // router / hc_down
        (1, 512, 2048, QAffineBits::B4, QAffineGroup::G128), // shared_expert.down_proj
        (7, 2048, 512, QAffineBits::B6, QAffineGroup::G128), // k_proj / v_proj
        (16, 4096, 2048, QAffineBits::B4, QAffineGroup::G64), // out_proj / o_proj
        (1, 4096, 512, QAffineBits::B8, QAffineGroup::G32), // large K with G32
    ];

    let mut worst_bf16 = 0.0f32;
    let mut worst_f32 = 0.0f32;

    for (ci, &(m, k, n, bits, group_size)) in cases.iter().enumerate() {
        let w_dense = values(2500 + ci as u64, n * k, Elem::F32, 0.04);
        let packed = pack_q_affine(&w_dense, n, k, bits, group_size, Elem::BF16);
        let qw = upload_q_affine(&packed);
        for elem in [Elem::BF16, Elem::F32] {
            let x = values(2600 + ci as u64, m * k, elem, 0.5);
            let xv = upload(elem, &x);
            let yv = zeros(elem, m * n);
            run(|b| ops().linear_q_affine(b, &qw, &xv, m as u32, &yv).unwrap());
            let got = read_f32(&yv);
            let twin = linear_q_affine_cpu(
                &packed.weight,
                &packed.scales,
                &packed.biases,
                n,
                k,
                bits,
                group_size,
                &x,
                m,
                elem,
            );
            let err = max_abs_diff(&got, &twin);
            let bar = if elem == Elem::F32 { 1e-4 } else { 1e-3 };
            assert!(
                err < bar,
                "qwen4 linear case {ci} ({bits:?}/{group_size:?} M={m} K={k} N={n} {elem:?}): max_abs {err:e}"
            );
            if elem == Elem::F32 {
                worst_f32 = worst_f32.max(err);
            } else {
                worst_bf16 = worst_bf16.max(err);
            }
        }
    }
    println!(
        "q_affine linear (qwen4 shapes) worst max_abs: f32={worst_f32:e}, bf16={worst_bf16:e}"
    );
}

#[test]
fn q_affine_embed_all_9_combos_and_oob() {
    let vocab = 64usize;
    let ids: Vec<u32> = vec![0, 17, 63, 5, 17, 64, 9999, 31];
    let ids_v = upload_u32(&ids);

    let mut worst_f32 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for (bi, &bits) in QAffineBits::ALL.iter().enumerate() {
        for (gi, &group_size) in QAffineGroup::ALL.iter().enumerate() {
            let g = group_size.group_size() as usize;
            for &dim in &[g, 512usize] {
                let seed = 4000 + (bi * 100 + gi * 10 + dim) as u64;
                let table_dense = values(seed, vocab * dim, Elem::F32, 0.25);
                for param_elem in [Elem::F32, Elem::BF16] {
                    let packed =
                        pack_q_affine(&table_dense, vocab, dim, bits, group_size, param_elem);
                    let qt = upload_q_affine(&packed);
                    for out_elem in [Elem::F32, Elem::BF16] {
                        let out_v = zeros(out_elem, ids.len() * dim);
                        run(|b| ops().embed_q_affine(b, &qt, &ids_v, &out_v).unwrap());
                        let got = read_f32(&out_v);
                        let twin = embed_q_affine_cpu(
                            &packed.weight,
                            &packed.scales,
                            &packed.biases,
                            vocab,
                            dim,
                            bits,
                            group_size,
                            &ids,
                            out_elem,
                        );
                        let err = max_abs_diff(&got, &twin);
                        let bar = if out_elem == Elem::F32 { 1e-4 } else { 1e-3 };
                        assert!(
                            err < bar,
                            "embed_q_affine {bits:?}/{group_size:?} D={dim} param={param_elem:?} out={out_elem:?}: max_abs {err:e}"
                        );
                        if out_elem == Elem::F32 {
                            worst_f32 = worst_f32.max(err);
                        } else {
                            worst_bf16 = worst_bf16.max(err);
                        }
                        for row in [5usize, 6] {
                            assert!(
                                got[row * dim..(row + 1) * dim].iter().all(|&v| v == 0.0),
                                "OOB id row {row} was not zero ({bits:?}/{group_size:?})"
                            );
                        }
                    }
                }
            }
        }
    }
    println!("q_affine embed (9 combos) worst max_abs: f32={worst_f32:e}, bf16={worst_bf16:e}");
}

#[test]
fn q_affine_moe_all_9_combos_shared_and_slotted() {
    let num_experts = 8usize;
    let top_k = 2usize;
    let rows = 5usize;
    // Include repeated experts, boundary expert (7), and OOB expert (8, 99 -> zeros).
    let expert_ids: Vec<u32> = vec![0, 3, 7, 2, 8, 1, 5, 99, 3, 3];
    let eids_v = upload_u32(&expert_ids);

    let mut worst_f32 = 0.0f32;
    let mut worst_bf16 = 0.0f32;

    for (bi, &bits) in QAffineBits::ALL.iter().enumerate() {
        for (gi, &group_size) in QAffineGroup::ALL.iter().enumerate() {
            let k = 256usize;
            let n = 67usize; // tests non-multiple-of-4 output tail
            let seed = 5000 + (bi * 100 + gi * 10) as u64;
            let w_dense = values(seed, num_experts * n * k, Elem::F32, 0.05);
            for param_elem in [Elem::F32, Elem::BF16] {
                let packed =
                    pack_q_affine_moe(&w_dense, num_experts, n, k, bits, group_size, param_elem);
                let qw = upload_q_affine_moe(&packed);

                for slotted in [false, true] {
                    let x_len = if slotted { rows * top_k * k } else { rows * k };
                    for elem in [Elem::F32, Elem::BF16] {
                        let x = values(seed + 300 + u64::from(slotted), x_len, elem, 0.8);
                        let xv = upload(elem, &x);
                        let yv = zeros(elem, rows * top_k * n);
                        run(|b| {
                            let inp = if slotted {
                                QAffineMoeInput::Slotted(&xv)
                            } else {
                                QAffineMoeInput::Shared(&xv)
                            };
                            ops()
                                .moe_linear_q_affine(
                                    b,
                                    &qw,
                                    inp,
                                    &eids_v,
                                    rows as u32,
                                    top_k as u32,
                                    &yv,
                                )
                                .unwrap()
                        });
                        let got = read_f32(&yv);
                        let twin = moe_linear_q_affine_cpu(
                            &packed.weight,
                            &packed.scales,
                            &packed.biases,
                            num_experts,
                            n,
                            k,
                            bits,
                            group_size,
                            &x,
                            slotted,
                            &expert_ids,
                            rows,
                            top_k,
                            elem,
                        );
                        let err = max_abs_diff(&got, &twin);
                        let bar = if elem == Elem::F32 { 1e-4 } else { 1e-3 };
                        assert!(
                            err < bar,
                            "moe_linear_q_affine {bits:?}/{group_size:?} slotted={slotted} param={param_elem:?} io={elem:?}: max_abs {err:e}"
                        );
                        if elem == Elem::F32 {
                            worst_f32 = worst_f32.max(err);
                        } else {
                            worst_bf16 = worst_bf16.max(err);
                        }

                        // Verify OOB expert slots (slot_idx 4 -> eid=8, slot_idx 7 -> eid=99) are exact zeros.
                        for oob_slot in [4usize, 7] {
                            assert!(
                                got[oob_slot * n..(oob_slot + 1) * n]
                                    .iter()
                                    .all(|&v| v == 0.0),
                                "OOB expert slot {oob_slot} was not zero"
                            );
                        }
                    }
                }
            }
        }
    }
    println!("q_affine moe (9 combos) worst max_abs: f32={worst_f32:e}, bf16={worst_bf16:e}");
}

#[test]
fn q_affine_moe_qwen4_realistic_shapes() {
    // Realistic Qwen4 switch_mlp shapes: E=8, top_k in {2, 8}, M in {1, 7, 16},
    // gate/up: K=2048 -> N=512 (Shared); down: K=512 -> N=2048 (Slotted); plus N=1 edge case.
    let cases = [
        (
            1usize,
            8usize,
            8usize,
            2048usize,
            512usize,
            false,
            QAffineBits::B4,
            QAffineGroup::G64,
        ),
        (7, 8, 8, 512, 2048, true, QAffineBits::B4, QAffineGroup::G64),
        (
            16,
            8,
            2,
            2048,
            512,
            false,
            QAffineBits::B6,
            QAffineGroup::G128,
        ),
        (7, 8, 8, 512, 1, true, QAffineBits::B8, QAffineGroup::G64),
    ];

    let mut worst_bf16 = 0.0f32;
    for (ci, &(m, e, top_k, k, n, slotted, bits, group_size)) in cases.iter().enumerate() {
        let w_dense = values(6100 + ci as u64, e * n * k, Elem::F32, 0.04);
        let packed = pack_q_affine_moe(&w_dense, e, n, k, bits, group_size, Elem::BF16);
        let qw = upload_q_affine_moe(&packed);

        let expert_ids: Vec<u32> = (0..m * top_k).map(|i| ((i * 3 + ci) % e) as u32).collect();
        let eids_v = upload_u32(&expert_ids);
        let x_len = if slotted { m * top_k * k } else { m * k };
        let x = values(6200 + ci as u64, x_len, Elem::BF16, 0.5);
        let xv = upload(Elem::BF16, &x);
        let yv = zeros(Elem::BF16, m * top_k * n);

        run(|b| {
            if slotted {
                ops()
                    .moe_linear_q_affine_slotted(b, &qw, &xv, &eids_v, m as u32, top_k as u32, &yv)
                    .unwrap()
            } else {
                ops()
                    .moe_linear_q_affine_shared(b, &qw, &xv, &eids_v, m as u32, top_k as u32, &yv)
                    .unwrap()
            }
        });
        let got = read_f32(&yv);
        let twin = moe_linear_q_affine_cpu(
            &packed.weight,
            &packed.scales,
            &packed.biases,
            e,
            n,
            k,
            bits,
            group_size,
            &x,
            slotted,
            &expert_ids,
            m,
            top_k,
            Elem::BF16,
        );
        let err = max_abs_diff(&got, &twin);
        assert!(
            err < 1e-3,
            "qwen4 moe case {ci} ({bits:?}/{group_size:?} M={m} E={e} tk={top_k} K={k} N={n} slotted={slotted}): max_abs {err:e}"
        );
        worst_bf16 = worst_bf16.max(err);
    }
    println!("q_affine moe (qwen4 shapes) worst max_abs: bf16={worst_bf16:e}");
}

#[test]
fn q_affine_linear_0_ulp_row_invariance() {
    let (k, n) = (512usize, 384usize);
    let max_m = 16usize;

    for (bi, &bits) in QAffineBits::ALL.iter().enumerate() {
        let group_size = match bits {
            QAffineBits::B3 => QAffineGroup::G64,
            QAffineBits::B4 => QAffineGroup::G64,
            QAffineBits::B6 => QAffineGroup::G128,
            QAffineBits::B8 => QAffineGroup::G32,
        };
        let w_dense = values(7000 + bi as u64, n * k, Elem::F32, 0.05);
        let packed = pack_q_affine(&w_dense, n, k, bits, group_size, Elem::BF16);
        let qw = upload_q_affine(&packed);

        for elem in [Elem::BF16, Elem::F32] {
            let x = values(7100 + bi as u64, max_m * k, elem, 1.0);
            let xv = upload(elem, &x);
            let full = zeros(elem, max_m * n);
            run(|b| {
                ops()
                    .linear_q_affine(b, &qw, &xv, max_m as u32, &full)
                    .unwrap()
            });
            let full_bytes = read_bytes(&full);
            let row_bytes = n * elem.size();

            for m in [1usize, 2, 3, 4, 5, 7, 8, 9] {
                let y = zeros(elem, m * n);
                run(|b| {
                    ops()
                        .linear_q_affine(b, &qw, &xv.slice(0, (m * k) as u64), m as u32, &y)
                        .unwrap()
                });
                assert_eq!(
                    read_bytes(&y),
                    full_bytes[..m * row_bytes],
                    "linear row invariance failed for {bits:?}/{group_size:?} {elem:?} M={m}"
                );
            }
        }
    }
}

#[test]
fn q_affine_moe_0_ulp_row_invariance_and_dense_match() {
    let (e, top_k, k, n) = (8usize, 4usize, 512usize, 256usize);
    let max_m = 8usize;
    let expert_ids: Vec<u32> = (0..max_m * top_k)
        .map(|i| ((i * 5 + 1) % e) as u32)
        .collect();
    let eids_full = upload_u32(&expert_ids);

    for (bi, &bits) in QAffineBits::ALL.iter().enumerate() {
        let group_size = QAffineGroup::G64;
        let w_dense = values(8000 + bi as u64, e * n * k, Elem::F32, 0.05);
        let packed = pack_q_affine_moe(&w_dense, e, n, k, bits, group_size, Elem::BF16);
        let qw = upload_q_affine_moe(&packed);

        for slotted in [false, true] {
            for elem in [Elem::BF16, Elem::F32] {
                let x_len = if slotted {
                    max_m * top_k * k
                } else {
                    max_m * k
                };
                let x = values(8100 + bi as u64, x_len, elem, 0.8);
                let xv = upload(elem, &x);
                let full = zeros(elem, max_m * top_k * n);
                run(|b| {
                    let inp = if slotted {
                        QAffineMoeInput::Slotted(&xv)
                    } else {
                        QAffineMoeInput::Shared(&xv)
                    };
                    ops()
                        .moe_linear_q_affine(
                            b,
                            &qw,
                            inp,
                            &eids_full,
                            max_m as u32,
                            top_k as u32,
                            &full,
                        )
                        .unwrap()
                });
                let full_bytes = read_bytes(&full);
                let tok_bytes = top_k * n * elem.size();

                // Verify M=1 vs M=8 exact 0-ULP bitwise identity.
                let m = 1usize;
                let x_slice_len = if slotted { m * top_k * k } else { m * k };
                let x1 = xv.slice(0, x_slice_len as u64);
                let e1 = eids_full.slice(0, (m * top_k) as u64);
                let y1 = zeros(elem, m * top_k * n);
                run(|b| {
                    let inp = if slotted {
                        QAffineMoeInput::Slotted(&x1)
                    } else {
                        QAffineMoeInput::Shared(&x1)
                    };
                    ops()
                        .moe_linear_q_affine(b, &qw, inp, &e1, m as u32, top_k as u32, &y1)
                        .unwrap()
                });
                assert_eq!(
                    read_bytes(&y1),
                    full_bytes[..tok_bytes],
                    "moe row invariance failed for {bits:?} slotted={slotted} {elem:?}"
                );

                // Also verify slot 0 of token 0 matches dense linear_q_affine on that expert bitwise.
                let eid0 = expert_ids[0] as usize;
                let words_e = n * bits.packed_words(k as u32) as usize;
                let groups_e = n * (k / group_size.group_size() as usize);
                let dense_w = QAffineWeight {
                    weight: qw.weight.slice((eid0 * words_e) as u64, words_e as u64),
                    scales: qw.scales.slice((eid0 * groups_e) as u64, groups_e as u64),
                    biases: qw.biases.slice((eid0 * groups_e) as u64, groups_e as u64),
                    out_features: n as u32,
                    in_features: k as u32,
                    bits,
                    group_size,
                };
                let y_dense = zeros(elem, n);
                run(|b| {
                    ops()
                        .linear_q_affine(b, &dense_w, &xv.slice(0, k as u64), 1, &y_dense)
                        .unwrap()
                });
                let slot_bytes = n * elem.size();
                assert_eq!(
                    read_bytes(&y_dense),
                    full_bytes[..slot_bytes],
                    "moe slot 0 did not match dense linear_q_affine bitwise ({bits:?} slotted={slotted} {elem:?})"
                );
            }
        }
    }
}

#[test]
fn q_affine_b8_g64_matches_q8_g64_bitwise() {
    let (m, k, n) = (9usize, 512usize, 259usize);
    let w_dense = values(9001, n * k, Elem::F32, 0.05);

    for param_elem in [Elem::BF16, Elem::F32] {
        let p_old = pack_q8_g64_cpu(&w_dense, n, k, param_elem);
        let p_new = pack_q_affine(
            &w_dense,
            n,
            k,
            QAffineBits::B8,
            QAffineGroup::G64,
            param_elem,
        );
        assert_eq!(p_old.weight, p_new.weight);
        assert_eq!(p_old.scales, p_new.scales);
        assert_eq!(p_old.biases, p_new.biases);

        let w_buf = upload_u32(&p_new.weight);
        let s_buf = upload(param_elem, &p_new.scales);
        let b_buf = upload(param_elem, &p_new.biases);

        let qw_old = Q8G64Weight {
            weight: w_buf.clone(),
            scales: s_buf.clone(),
            biases: b_buf.clone(),
            out_features: n as u32,
            in_features: k as u32,
        };
        let qw_new = QAffineWeight {
            weight: w_buf,
            scales: s_buf,
            biases: b_buf,
            out_features: n as u32,
            in_features: k as u32,
            bits: QAffineBits::B8,
            group_size: QAffineGroup::G64,
        };

        // 1. Linear bitwise equality.
        for x_elem in [Elem::BF16, Elem::F32] {
            let x = values(9002, m * k, x_elem, 0.75);
            let xv = upload(x_elem, &x);
            for y_elem in [Elem::BF16, Elem::F32] {
                let y_old = zeros(y_elem, m * n);
                let y_new = zeros(y_elem, m * n);
                run(|b| {
                    ops()
                        .linear_q8_g64(b, &qw_old, &xv, m as u32, &y_old)
                        .unwrap();
                    ops()
                        .linear_q_affine(b, &qw_new, &xv, m as u32, &y_new)
                        .unwrap();
                });
                assert_eq!(
                    read_bytes(&y_new),
                    read_bytes(&y_old),
                    "B8+G64 linear diverged from q8_g64 (param={param_elem:?} x={x_elem:?} y={y_elem:?})"
                );
            }
        }

        // 2. Embed bitwise equality (including OOB id).
        let ids: Vec<u32> = vec![0, 13, 258, 259, 42, 999];
        let ids_v = upload_u32(&ids);
        for out_elem in [Elem::BF16, Elem::F32] {
            let o_old = zeros(out_elem, ids.len() * k);
            let o_new = zeros(out_elem, ids.len() * k);
            run(|b| {
                ops().embed_q8_g64(b, &qw_old, &ids_v, &o_old).unwrap();
                ops().embed_q_affine(b, &qw_new, &ids_v, &o_new).unwrap();
            });
            assert_eq!(
                read_bytes(&o_new),
                read_bytes(&o_old),
                "B8+G64 embed diverged from q8_g64 (param={param_elem:?} out={out_elem:?})"
            );
        }
    }
}

#[test]
fn q_affine_refusals() {
    let b = backend();
    let mut batch = b.begin();

    // K not a multiple of group_size (64 not multiple of 128).
    let bad_k = QAffineWeight {
        weight: zeros(Elem::U32, 8 * 8),
        scales: zeros(Elem::BF16, 8),
        biases: zeros(Elem::BF16, 8),
        out_features: 8,
        in_features: 64,
        bits: QAffineBits::B4,
        group_size: QAffineGroup::G128,
    };
    let x64 = zeros(Elem::BF16, 64);
    let y8 = zeros(Elem::BF16, 8);
    assert!(
        ops()
            .linear_q_affine(&mut batch, &bad_k, &x64, 1, &y8)
            .is_err()
    );

    // Mismatched scales (BF16) vs biases (F32).
    let mismatched_params = QAffineWeight {
        weight: zeros(Elem::U32, 8 * 8),
        scales: zeros(Elem::BF16, 8),
        biases: zeros(Elem::F32, 8),
        out_features: 8,
        in_features: 64,
        bits: QAffineBits::B4,
        group_size: QAffineGroup::G64,
    };
    assert!(
        ops()
            .linear_q_affine(&mut batch, &mismatched_params, &x64, 1, &y8)
            .is_err()
    );

    // Unsupported F16 scale/bias dtype.
    let f16_params = QAffineWeight {
        weight: zeros(Elem::U32, 8 * 8),
        scales: zeros(Elem::F16, 8),
        biases: zeros(Elem::F16, 8),
        out_features: 8,
        in_features: 64,
        bits: QAffineBits::B4,
        group_size: QAffineGroup::G64,
    };
    assert!(
        ops()
            .linear_q_affine(&mut batch, &f16_params, &x64, 1, &y8)
            .is_err()
    );

    // Zero rows.
    let good_w = QAffineWeight {
        weight: zeros(Elem::U32, 8 * 8),
        scales: zeros(Elem::BF16, 8),
        biases: zeros(Elem::BF16, 8),
        out_features: 8,
        in_features: 64,
        bits: QAffineBits::B4,
        group_size: QAffineGroup::G64,
    };
    assert!(
        ops()
            .linear_q_affine(&mut batch, &good_w, &x64, 0, &y8)
            .is_err()
    );

    // MoE refusals: zero top_k, wrong x len for slotted vs shared, mismatched scales/biases.
    let good_moe = QAffineMoeWeight {
        weight: zeros(Elem::U32, 4 * 8 * 12),
        scales: zeros(Elem::BF16, 4 * 8),
        biases: zeros(Elem::BF16, 4 * 8),
        num_experts: 4,
        out_features: 8,
        in_features: 64,
        bits: QAffineBits::B6,
        group_size: QAffineGroup::G64,
    };
    let eids = upload_u32(&[0, 1]);
    let y_moe = zeros(Elem::BF16, 2 * 8);
    assert!(
        ops()
            .moe_linear_q_affine_shared(&mut batch, &good_moe, &x64, &eids, 1, 0, &y_moe)
            .is_err()
    );
    // Shared x passed to Slotted (expects 2*64, got 64).
    assert!(
        ops()
            .moe_linear_q_affine_slotted(&mut batch, &good_moe, &x64, &eids, 1, 2, &y_moe)
            .is_err()
    );
}
