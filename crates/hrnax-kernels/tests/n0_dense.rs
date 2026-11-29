//! `hrnax-n-dense`: exact BF16 attention linears (`n0_dense`) on Metal vs the CPU f64 oracle, and
//! 0-ULP invariance: M=1 == M=2..17 rows, fused multi-projection == one launch per projection.
//! Synthetic weights only.

mod common;

use common::n0::rand_bf16_bytes;
use gpu_rt::{Backend, Elem, MetalBackend, View};
use hrnax_kernels::{Bf16DenseLinear, Bf16Proj, HwClass};
use hrnax_ref::SplitMix64;
use hrnax_ref::native::{decode_bf16_le, matmul_dense_f64};

fn run<F: FnOnce(&mut <MetalBackend as Backend>::Batch)>(b: &MetalBackend, f: F) {
    let mut batch = b.begin();
    f(&mut batch);
    b.wait(b.commit(batch)).expect("batch");
}

fn lin(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    n: u32,
    k: u32,
) -> (Bf16DenseLinear<MetalBackend>, Vec<f64>) {
    let wb = rand_bf16_bytes(rng, n, k, 0.02);
    let w = Bf16DenseLinear {
        w: common::upload_bytes(b, Elem::U8, &wb),
        in_features: k,
        out_features: n,
    };
    w.check().expect("valid");
    (w, decode_bf16_le(&wb))
}

/// Inkling 2 Mini attention shapes: q, r, gate, k, v (in 2304) and o (in 3072).
const QRGKV: [u32; 5] = [3072, 384, 3072, 1024, 1024];

#[test]
fn bf16_project_matches_oracle_and_is_row_invariant() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xD0_0001);
    for (n, k) in [(384u32, 2304u32), (2304, 3072), (200, 256)] {
        let (l, w) = lin(&b, &mut rng, n, k);
        for act in [Elem::BF16, Elem::F16, Elem::F32] {
            let raw = common::rand_normal_f32(&mut rng, 17 * k as usize, 0.8);
            let x_f64 = common::round_elem_f64(act, &raw);
            let x = common::upload_f32(&b, act, &raw);
            let want = matmul_dense_f64(&x_f64, &w, 17, n as usize, k as usize);
            let row = n as usize * 4;
            let out1 = common::alloc_out(&b, Elem::F32, n as usize);
            let mut m1 = Vec::new();
            for r in 0..17u32 {
                let xr = x.slice(u64::from(r * k), u64::from(k));
                run(&b, |batch| {
                    kr.bf16_project(batch, &l, &xr, 1, &out1).unwrap()
                });
                m1.extend(common::read_raw(&b, &out1));
            }
            let got = gpu_rt::elem::host::decode_f32(Elem::F32, &m1);
            let rel = common::rel_rms(&got, &want);
            assert!(rel <= 1e-6, "{n}x{k} {act:?}: rel {rel:.3e}");
            for m in [2u32, 3, 7, 8, 9, 12, 16] {
                let out = common::alloc_out(&b, Elem::F32, (m * n) as usize);
                let xm = x.slice(0, u64::from(m * k));
                run(&b, |batch| {
                    kr.bf16_project(batch, &l, &xm, m, &out).unwrap()
                });
                assert_eq!(
                    common::read_raw(&b, &out),
                    m1[..m as usize * row].to_vec(),
                    "{n}x{k} {act:?}: 0-ULP M=1 vs M={m}"
                );
            }
            // M > 16 routes through NAX matmul2d on HwClass::Nax (oracle parity <= 1e-6),
            // and stays 0-ULP on HwClass::Simd.
            let xm17 = x.slice(0, u64::from(17 * k));
            let out17 = common::alloc_out(&b, Elem::F32, (17 * n) as usize);
            run(&b, |batch| {
                kr.bf16_project(batch, &l, &xm17, 17, &out17).unwrap()
            });
            if kr.hw_class() == HwClass::Simd {
                assert_eq!(
                    common::read_raw(&b, &out17),
                    m1,
                    "{n}x{k} {act:?}: 0-ULP M=1 vs M=17 (Simd)"
                );
            } else {
                let rel17 = common::rel_rms(&common::read_f32(&b, &out17), &want);
                assert!(rel17 <= 1e-6, "{n}x{k} {act:?} M=17 NAX: rel {rel17:.3e}");
            }
        }
    }
}

#[test]
fn bf16_multi_is_0ulp_identical_to_single_launches() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xD0_0002);
    let k = 2304u32;
    let lins: Vec<_> = QRGKV.iter().map(|&n| lin(&b, &mut rng, n, k).0).collect();
    for act in [Elem::BF16, Elem::F16, Elem::F32] {
        // Three distinct inputs (q/r/gate share one, k and v their own), as Inkling's groups.
        let xs: Vec<View<MetalBackend>> = (0..3)
            .map(|_| {
                let raw = common::rand_normal_f32(&mut rng, 16 * k as usize, 0.8);
                common::upload_f32(&b, act, &raw)
            })
            .collect();
        let x_of = |i: usize| match i {
            0..=2 => 0,
            3 => 1,
            _ => 2,
        };
        for m in [1u32, 4, 8, 9, 12, 13, 16] {
            for count in 2..=5usize {
                let singles: Vec<_> = (0..count)
                    .map(|i| common::alloc_out(&b, Elem::F32, (m * QRGKV[i]) as usize))
                    .collect();
                let fused: Vec<_> = (0..count)
                    .map(|i| common::alloc_out(&b, Elem::F32, (m * QRGKV[i]) as usize))
                    .collect();
                let xm: Vec<_> = xs.iter().map(|x| x.slice(0, u64::from(m * k))).collect();
                run(&b, |batch| {
                    for i in 0..count {
                        kr.bf16_project(batch, &lins[i], &xm[x_of(i)], m, &singles[i])
                            .unwrap();
                    }
                    let projs: Vec<_> = (0..count)
                        .map(|i| Bf16Proj {
                            lin: &lins[i],
                            x: &xm[x_of(i)],
                            out: &fused[i],
                        })
                        .collect();
                    kr.bf16_project_multi(batch, &projs, m).unwrap();
                });
                for i in 0..count {
                    assert_eq!(
                        common::read_raw(&b, &singles[i]),
                        common::read_raw(&b, &fused[i]),
                        "{act:?} M={m} count={count} proj {i}"
                    );
                }
            }
        }
    }
}

#[test]
fn bf16_prefill_for_linear_matches_oracle() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }
    let mut rng = SplitMix64::new(0xD0_0003);
    for (n, k, m) in [(3072u32, 2304u32, 96u32), (2304, 3072, 70), (384, 2304, 33)] {
        let (l, w) = lin(&b, &mut rng, n, k);
        let raw = common::rand_normal_f32(&mut rng, (m * k) as usize, 0.8);
        let x_f64 = common::round_elem_f64(Elem::BF16, &raw);
        let x = common::upload_f32(&b, Elem::BF16, &raw);
        let want = matmul_dense_f64(&x_f64, &w, m as usize, n as usize, k as usize);
        let out = common::alloc_out(&b, Elem::F32, (m * n) as usize);
        run(&b, |batch| kr.bf16_prefill(batch, &l, &x, m, &out).unwrap());
        let rel = common::rel_rms(&common::read_f32(&b, &out), &want);
        assert!(rel <= 1e-6, "prefill {n}x{k} M={m}: rel {rel:.3e}");
    }
}

#[test]
fn bf16_prefill_planes_reproduce_f16_and_f32_inputs() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }
    let mut rng = SplitMix64::new(0xD0_0004);
    for (n, k, m) in [(3072u32, 2304u32, 96u32), (384, 2304, 33)] {
        let (l, w) = lin(&b, &mut rng, n, k);
        let raw = common::rand_normal_f32(&mut rng, (m * k) as usize, 0.8);
        for (act, passes) in [
            (Elem::BF16, 1u32),
            (Elem::F16, 2),
            (Elem::F32, 3),
            (Elem::F32, 1),
        ] {
            let x_f64: Vec<f64> = match (act, passes) {
                (Elem::F32, 1) => common::round_elem_f64(Elem::BF16, &raw),
                _ => common::round_elem_f64(act, &raw),
            };
            let x = common::upload_f32(&b, act, &raw);
            let want = matmul_dense_f64(&x_f64, &w, m as usize, n as usize, k as usize);
            let out = common::alloc_out(&b, Elem::F32, (m * n) as usize);
            run(&b, |batch| {
                kr.bf16_prefill_planes(batch, &l, &x, m, passes, &out)
                    .unwrap()
            });
            let rel = common::rel_rms(&common::read_f32(&b, &out), &want);
            assert!(
                rel <= 1e-6,
                "planes {n}x{k} {act:?} x{passes}: rel {rel:.3e}"
            );
        }
    }
}

#[test]
fn bf16_prefill_half_planes_match_oracle_and_are_chunk_invariant() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }
    let mut rng = SplitMix64::new(0xD0_0005);
    for (n, k, m) in [
        (3072u32, 2304u32, 96u32),
        (1024, 2304, 64),
        (384, 2304, 40),
        (2304, 3072, 70),
    ] {
        let (l, w) = lin(&b, &mut rng, n, k);
        let raw = common::rand_normal_f32(&mut rng, (m * k) as usize, 0.8);
        for (act, passes) in [(Elem::F16, 1u32), (Elem::F32, 2u32)] {
            let x_f64 = common::round_elem_f64(act, &raw);
            let x = common::upload_f32(&b, act, &raw);
            let want = matmul_dense_f64(&x_f64, &w, m as usize, n as usize, k as usize);
            let out = common::alloc_out(&b, Elem::F32, (m * n) as usize);
            run(&b, |batch| {
                kr.bf16_prefill_half_planes(batch, &l, &x, m, passes, &out)
                    .unwrap()
            });
            let rel = common::rel_rms(&common::read_f32(&b, &out), &want);
            assert!(
                rel <= 1e-6,
                "half planes {n}x{k} {act:?} x{passes}: rel {rel:.3e}"
            );
            if m == 40 {
                let full_raw = common::read_raw(&b, &out);
                let row_b = (n * 4) as usize;
                for chunk in [1u32, 5, 16, 33] {
                    let mut got_raw = Vec::with_capacity(full_raw.len());
                    let mut off = 0u32;
                    while off < m {
                        let c = (m - off).min(chunk);
                        let xc = x.slice(u64::from(off * k), u64::from(c * k));
                        let oc = common::alloc_out(&b, Elem::F32, (c * n) as usize);
                        run(&b, |batch| {
                            kr.bf16_prefill_half_planes(batch, &l, &xc, c, passes, &oc)
                                .unwrap()
                        });
                        got_raw.extend(common::read_raw(&b, &oc));
                        off += c;
                    }
                    assert_eq!(
                        got_raw.len(),
                        m as usize * row_b,
                        "half planes chunk len mismatch"
                    );
                    assert_eq!(
                        got_raw, full_raw,
                        "half planes {n}x{k} {act:?} x{passes} chunk={chunk}: not 0-ULP invariant"
                    );
                }
            }
        }
    }
}

#[test]
fn bf16_project_and_multi_m17_to_m64_match_oracle() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xD0_1764);
    let k = 2304u32;
    let ns = [3072u32, 384, 1024, 24];
    let pairs: Vec<_> = ns.iter().map(|&n| lin(&b, &mut rng, n, k)).collect();
    for act in [Elem::F32, Elem::F16, Elem::BF16] {
        let raw = common::rand_normal_f32(&mut rng, 64 * k as usize, 0.8);
        let x_f64 = common::round_elem_f64(act, &raw);
        let x = common::upload_f32(&b, act, &raw);
        let wants: Vec<Vec<f64>> = pairs
            .iter()
            .map(|(l, w)| matmul_dense_f64(&x_f64, w, 64, l.out_features as usize, k as usize))
            .collect();
        for &m in &[17u32, 32, 48, 64] {
            let xm = x.slice(0, u64::from(m * k));
            let single_out = common::alloc_out(&b, Elem::F32, (m * ns[0]) as usize);
            run(&b, |batch| {
                kr.bf16_project(batch, &pairs[0].0, &xm, m, &single_out)
                    .unwrap()
            });
            let rel_s = common::rel_rms(
                &common::read_f32(&b, &single_out),
                &wants[0][..(m * ns[0]) as usize],
            );
            assert!(rel_s <= 1e-6, "bf16_project {act:?} M={m}: rel {rel_s:.3e}");

            let outs: Vec<_> = ns
                .iter()
                .map(|&n| common::alloc_out(&b, Elem::F32, (m * n) as usize))
                .collect();
            let projs: Vec<_> = pairs
                .iter()
                .zip(&outs)
                .map(|((l, _), o)| Bf16Proj {
                    lin: l,
                    x: &xm,
                    out: o,
                })
                .collect();
            run(&b, |batch| kr.bf16_project_multi(batch, &projs, m).unwrap());
            for (i, o) in outs.iter().enumerate() {
                let rel_m =
                    common::rel_rms(&common::read_f32(&b, o), &wants[i][..(m * ns[i]) as usize]);
                assert!(
                    rel_m <= 1e-6,
                    "bf16_project_multi {act:?} M={m} proj={i}: rel {rel_m:.3e}"
                );
            }
        }
    }
}
