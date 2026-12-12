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
    // Mixed output dtypes (BF16 + F32 + F16) in a single fused bf16_project_multi dispatch:
    // strict 0-ULP identity against individual bf16_project calls.
    let mixed_outs = [Elem::BF16, Elem::BF16, Elem::F32, Elem::F32, Elem::F16];
    let x_bf16 = common::upload_f32(
        &b,
        Elem::BF16,
        &common::rand_normal_f32(&mut rng, 16 * k as usize, 0.8),
    );
    for m in [1u32, 4, 8, 16] {
        let xm = x_bf16.slice(0, u64::from(m * k));
        let singles: Vec<_> = mixed_outs
            .iter()
            .enumerate()
            .map(|(i, &oe)| common::alloc_out(&b, oe, (m * QRGKV[i]) as usize))
            .collect();
        let fused: Vec<_> = mixed_outs
            .iter()
            .enumerate()
            .map(|(i, &oe)| common::alloc_out(&b, oe, (m * QRGKV[i]) as usize))
            .collect();
        run(&b, |batch| {
            for i in 0..mixed_outs.len() {
                kr.bf16_project(batch, &lins[i], &xm, m, &singles[i])
                    .unwrap();
            }
            let projs: Vec<_> = (0..mixed_outs.len())
                .map(|i| Bf16Proj {
                    lin: &lins[i],
                    x: &xm,
                    out: &fused[i],
                })
                .collect();
            kr.bf16_project_multi(batch, &projs, m).unwrap();
        });
        for i in 0..mixed_outs.len() {
            assert_eq!(
                common::read_raw(&b, &singles[i]),
                common::read_raw(&b, &fused[i]),
                "mixed OutT {:?} M={m} proj {i}",
                mixed_outs[i]
            );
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

#[test]
#[ignore = "M5 Max BF16 NAX prefill tile, store-path & multi-GEMM sweep on Qwen4 shapes"]
fn bench_bf16_nax_tiles_qwen4() {
    use gpu_rt::{Arg, Instance, KernelDef, Lang, Launch, PipelineHints, TemplateValue};

    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }

    const MPP: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";

    // Variant A: Direct op.run(mA, mB, mC) into device bfloat/float (0 B TG SRAM, no coop tensor).
    const DIRECT_RUN_MSL: &str = r#"
const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) return;
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, RELAXED != 0,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
TA A(const_cast<device bfloat*>(x), dextents<int32_t, 2>(k_dim, m_dim));
TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w)), dextents<int32_t, 2>(k_dim, n_dim));
TC C(out, dextents<int32_t, 2>(n_dim, m_dim));
auto mA = A.slice(0, m0);
auto mB = B.slice(0, n0);
auto mC = C.slice(n0, m0);
op.run(mA, mB, mC);
"#;

    // Variant B: Current acc<float> with direct F32 output (to measure raw compute ceiling without TG cast).
    const F32_DIRECT_MSL: &str = r#"
const int n0 = int(threadgroup_position_in_grid.x) * TN;
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim || n0 >= n_dim) return;
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
TA A(const_cast<device bfloat*>(x), dextents<int32_t, 2>(k_dim, m_dim));
TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w)), dextents<int32_t, 2>(k_dim, n_dim));
TC C(reinterpret_cast<device float*>(out), dextents<int32_t, 2>(n_dim, m_dim));
auto mA = A.slice(0, m0);
auto mB = B.slice(0, n0);
auto mC = C.slice(n0, m0);
op.run(mA, mB, mC);
"#;

    // 1. First verify exact accuracy of DIRECT_RUN and COOP_STORE against f64 oracle & n0_bf16_prefill!
    let mut rng = SplitMix64::new(0xBF16_2026);
    {
        let (m, n, k) = (137u32, 2048u32, 2048u32);
        let (l, w_f64) = lin(&b, &mut rng, n, k);
        let raw = common::rand_normal_f32(&mut rng, (m * k) as usize, 0.8);
        let x_f64 = common::round_elem_f64(Elem::BF16, &raw);
        let x = common::upload_f32(&b, Elem::BF16, &raw);
        let want_f64 = matmul_dense_f64(&x_f64, &w_f64, m as usize, n as usize, k as usize);
        let want_bf16_f64: Vec<f64> = want_f64
            .iter()
            .map(|&v| f64::from(half::bf16::from_f32(v as f32).to_f32()))
            .collect();

        let out_ref = common::alloc_out(&b, Elem::BF16, (m * n) as usize);
        run(&b, |batch| {
            kr.n0_bf16_prefill(batch, &l.w, n, k, &x, m, (64, 64, 4), &out_ref)
                .unwrap();
        });
        let ref_f32 = common::read_f32(&b, &out_ref);
        let ref_bits = common::read_raw(&b, &out_ref);
        println!(
            "Parity baseline n0_bf16_prefill(64,64,4) BF16 out vs f64_bf16: rel_rms={:.3e}",
            common::rel_rms(&ref_f32, &want_bf16_f64)
        );

        for (label, relaxed) in [
            ("DIRECT_RUN (relaxed=false)", false),
            ("DIRECT_RUN (relaxed=true)", true),
        ] {
            let def = KernelDef {
                name: "test_bf16_probe",
                lang: Lang::Msl,
                header: MPP.into(),
                body: DIRECT_RUN_MSL.into(),
                inputs: vec!["x", "w", "m_dim", "n_dim", "k_dim"],
                outputs: vec!["out"],
            };
            let tpls = vec![
                ("TM", TemplateValue::Int(64)),
                ("TN", TemplateValue::Int(64)),
                ("NSG", TemplateValue::Int(4)),
                ("OutT", TemplateValue::Type(Elem::BF16)),
                ("RELAXED", TemplateValue::Int(i32::from(relaxed))),
            ];
            let hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([128, 1, 1]),
                max_threads_per_threadgroup: Some(128),
                persistent: false,
            };
            let inst = Instance {
                templates: &tpls,
                inputs: &[
                    (Elem::BF16, false),
                    (Elem::U8, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                outputs: &[Elem::BF16],
            };
            match b.pipeline_with_hints(&def, &inst, hints) {
                Ok(pipe) => {
                    let out_cand = common::alloc_out(&b, Elem::BF16, (m * n) as usize);
                    run(&b, |batch| {
                        b.dispatch(
                            batch,
                            &Launch {
                                pipeline: &pipe,
                                inputs: &[
                                    Arg::Buf(&x),
                                    Arg::Buf(&l.w),
                                    Arg::scalar_i32(m as i32),
                                    Arg::scalar_i32(n as i32),
                                    Arg::scalar_i32(k as i32),
                                ],
                                outputs: &[&out_cand],
                                grid: [n.div_ceil(64) * 128, m.div_ceil(64), 1],
                                group: [128, 1, 1],
                            },
                        )
                        .unwrap();
                    });
                    let cand_f32 = common::read_f32(&b, &out_cand);
                    let cand_bits = common::read_raw(&b, &out_cand);
                    let mut max_ulp = 0u32;
                    for (a, c) in ref_bits
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(cand_bits.as_chunks::<2>().0)
                    {
                        let ua = u16::from_le_bytes(*a);
                        let uc = u16::from_le_bytes(*c);
                        if ua != uc {
                            max_ulp = max_ulp.max(ua.abs_diff(uc) as u32);
                        }
                    }
                    println!(
                        "  {label:30}: COMPILE OK | rel_rms_vs_f64={:.3e} | max_ulp_vs_ref={max_ulp}",
                        common::rel_rms(&cand_f32, &want_bf16_f64)
                    );
                }
                Err(e) => {
                    println!("  {label:30}: COMPILE ERR: {e}");
                }
            }
        }
    }

    // 2. Sweep tiles on SLC-cold real Qwen4 BF16 shapes!
    let max_m = 4096u32;
    let max_n = 12288u32;
    let max_k = 8192u32;
    // 6 rotating weight banks of 12288 * 2048 * 2 B = 48 MiB each -> 288 MiB > 2x M5 Max SLC!
    let n_banks = 6usize;
    let bank_bytes = (max_n as usize) * 2048 * 2;
    let mut w_banks = Vec::with_capacity(n_banks);
    for i in 0..n_banks {
        let mut buf = vec![0u8; bank_bytes];
        for (j, ch) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v: u16 = if (i + j) % 3 == 0 { 0x3C00 } else { 0xBC00 };
            ch.copy_from_slice(&v.to_le_bytes());
        }
        w_banks.push(common::upload_bytes(&b, Elem::U8, &buf));
    }
    let x_buf = common::alloc_out(&b, Elem::BF16, (max_m * max_k) as usize);
    let out_buf = common::alloc_out(&b, Elem::BF16, (max_m * max_n) as usize);

    let tiles: &[(u32, u32, u32)] = &[
        (64, 64, 4),
        (128, 64, 4),
        (64, 128, 4),
        (128, 128, 4),
        (128, 128, 8),
        (64, 128, 8),
        (128, 64, 8),
        (64, 64, 2),
        (128, 64, 2),
        (64, 128, 2),
    ];

    let shapes: &[(&str, u32, u32, u32)] = &[
        ("DN qkv   M=512", 512, 8192, 2048),
        ("DN qkv   M=2048", 2048, 8192, 2048),
        ("DN z     M=2048", 2048, 4096, 2048),
        ("DN qkv+z M=2048", 2048, 12288, 2048),
        ("DN out   M=2048", 2048, 2048, 4096),
        ("QSA k/v  M=2048", 2048, 512, 2048),
        ("QSA qkv  M=2048", 2048, 9216, 2048),
        ("HC down  M=2048", 2048, 512, 8192),
        ("HC up    M=2048", 2048, 8192, 512),
        ("DN qkv   M=4096", 4096, 8192, 2048),
        ("DN out   M=4096", 4096, 2048, 4096),
    ];

    let def_direct = KernelDef {
        name: "bench_bf16_direct",
        lang: Lang::Msl,
        header: MPP.into(),
        body: DIRECT_RUN_MSL.into(),
        inputs: vec!["x", "w", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    };

    let _ = F32_DIRECT_MSL;
    for &(relaxed, mode_name) in &[
        (false, "DIRECT_RUN(relaxed=false)"),
        (true, "DIRECT_RUN(relaxed=true)"),
    ] {
        println!("\n=== BF16 NAX Tile Sweep [{mode_name}] (TFLOP/s, median of 7, SLC-cold) ===");
        print!("{:16}", "Shape");
        print!(" | {:>9}", "BASE 64x64");
        for &(tm, tn, nsg) in tiles {
            print!(" | {:>3}x{:<3}s{:<1}", tm, tn, nsg);
        }
        println!();

        for &(sname, m, n, k) in shapes {
            let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
            let x_v = x_buf.slice(0, u64::from(m) * u64::from(k));
            let o_v = out_buf.slice(0, u64::from(m) * u64::from(n));
            let w_bytes = u64::from(n) * u64::from(k) * 2;
            let reps = if m <= 512 { 12usize } else { 6usize };

            // Baseline current n0_bf16_prefill (64,64,4)
            let base_tf = {
                for _ in 0..2 {
                    let mut batch = b.begin();
                    let w_v = w_banks[0].slice(0, w_bytes);
                    kr.n0_bf16_prefill(&mut batch, &w_v, n, k, &x_v, m, (64, 64, 4), &o_v)
                        .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                }
                let mut ts = Vec::with_capacity(7);
                for _ in 0..7 {
                    let mut batch = b.begin();
                    for r in 0..reps {
                        let w_v = w_banks[r % n_banks].slice(0, w_bytes);
                        kr.n0_bf16_prefill(&mut batch, &w_v, n, k, &x_v, m, (64, 64, 4), &o_v)
                            .unwrap();
                    }
                    b.wait(b.commit(batch)).unwrap();
                    ts.push(b.last_batch_timing().gpu_seconds / (reps as f64));
                }
                ts.sort_by(f64::total_cmp);
                flops / ts[ts.len() / 2] / 1e12
            };

            print!("{sname:16} | {base_tf:9.2}");
            for &(tm, tn, nsg) in tiles {
                let tg = nsg * 32;
                let hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([tg, 1, 1]),
                    max_threads_per_threadgroup: Some(tg),
                    persistent: false,
                };
                let inst = Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(tm as i32)),
                        ("TN", TemplateValue::Int(tn as i32)),
                        ("NSG", TemplateValue::Int(nsg as i32)),
                        ("OutT", TemplateValue::Type(Elem::BF16)),
                        ("RELAXED", TemplateValue::Int(i32::from(relaxed))),
                    ],
                    inputs: &[
                        (Elem::BF16, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::BF16],
                };
                let pipe = b.pipeline_with_hints(&def_direct, &inst, hints);
                let Ok(pipe) = pipe else {
                    print!(" | {:>9}", "ERR");
                    continue;
                };
                for _ in 0..2 {
                    let mut batch = b.begin();
                    let w_v = w_banks[0].slice(0, w_bytes);
                    b.dispatch(
                        &mut batch,
                        &Launch {
                            pipeline: &pipe,
                            inputs: &[
                                Arg::Buf(&x_v),
                                Arg::Buf(&w_v),
                                Arg::scalar_i32(m as i32),
                                Arg::scalar_i32(n as i32),
                                Arg::scalar_i32(k as i32),
                            ],
                            outputs: &[&o_v],
                            grid: [n.div_ceil(tn) * tg, m.div_ceil(tm), 1],
                            group: [tg, 1, 1],
                        },
                    )
                    .unwrap();
                    b.wait(b.commit(batch)).unwrap();
                }
                let mut ts = Vec::with_capacity(7);
                for _ in 0..7 {
                    let mut batch = b.begin();
                    for r in 0..reps {
                        let w_v = w_banks[r % n_banks].slice(0, w_bytes);
                        b.dispatch(
                            &mut batch,
                            &Launch {
                                pipeline: &pipe,
                                inputs: &[
                                    Arg::Buf(&x_v),
                                    Arg::Buf(&w_v),
                                    Arg::scalar_i32(m as i32),
                                    Arg::scalar_i32(n as i32),
                                    Arg::scalar_i32(k as i32),
                                ],
                                outputs: &[&o_v],
                                grid: [n.div_ceil(tn) * tg, m.div_ceil(tm), 1],
                                group: [tg, 1, 1],
                            },
                        )
                        .unwrap();
                    }
                    b.wait(b.commit(batch)).unwrap();
                    ts.push(b.last_batch_timing().gpu_seconds / (reps as f64));
                }
                ts.sort_by(f64::total_cmp);
                let tf = flops / ts[ts.len() / 2] / 1e12;
                print!(" | {tf:9.2}");
            }
            println!();
        }
    }
}

#[test]
#[ignore = "M5 Max A/B: fused BF16 multi-GEMM prefill vs separate launches on DeltaNet & QSA shapes"]
fn bench_bf16_multi_prefill_qwen4() {
    use gpu_rt::{Arg, Instance, KernelDef, Lang, Launch, PipelineHints, TemplateValue};

    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }

    const MPP: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";
    // Clean-room 2-proj and 3-proj shared-X BF16 NAX prefill multi-GEMM (direct op.run -> OutT).
    const MULTI2_MSL: &str = r#"
const int t_x = int(threadgroup_position_in_grid.x);
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim) return;
constexpr int T0 = (N0 + TN - 1) / TN;
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
TA A(const_cast<device bfloat*>(x), dextents<int32_t, 2>(K_DIM, m_dim));
auto mA = A.slice(0, m0);
if (t_x < T0) {
  const int n0 = t_x * TN;
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w0)), dextents<int32_t, 2>(K_DIM, N0));
  TC C(out0, dextents<int32_t, 2>(N0, m_dim));
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
} else {
  const int n0 = (t_x - T0) * TN;
  if (n0 >= N1) return;
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w1)), dextents<int32_t, 2>(K_DIM, N1));
  TC C(out1, dextents<int32_t, 2>(N1, m_dim));
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}
"#;
    const MULTI3_MSL: &str = r#"
const int t_x = int(threadgroup_position_in_grid.x);
const int m0 = int(threadgroup_position_in_grid.y) * TM;
if (m0 >= m_dim) return;
constexpr int T0 = (N0 + TN - 1) / TN;
constexpr int T1 = T0 + (N1 + TN - 1) / TN;
using TA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>;
using TC = tensor<device OutT, dextents<int32_t, 2>, tensor_inline>;
constexpr auto desc = matmul2d_descriptor(
    TM, TN, static_cast<int>(dynamic_extent), false, true, false,
    matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<NSG>> op;
TA A(const_cast<device bfloat*>(x), dextents<int32_t, 2>(K_DIM, m_dim));
auto mA = A.slice(0, m0);
if (t_x < T0) {
  const int n0 = t_x * TN;
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w0)), dextents<int32_t, 2>(K_DIM, N0));
  TC C(out0, dextents<int32_t, 2>(N0, m_dim));
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
} else if (t_x < T1) {
  const int n0 = (t_x - T0) * TN;
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w1)), dextents<int32_t, 2>(K_DIM, N1));
  TC C(out1, dextents<int32_t, 2>(N1, m_dim));
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
} else {
  const int n0 = (t_x - T1) * TN;
  if (n0 >= N2) return;
  TB B(reinterpret_cast<device bfloat*>(const_cast<device uint8_t*>(w2)), dextents<int32_t, 2>(K_DIM, N2));
  TC C(out2, dextents<int32_t, 2>(N2, m_dim));
  auto mB = B.slice(0, n0);
  auto mC = C.slice(n0, m0);
  op.run(mA, mB, mC);
}
"#;

    let def2 = KernelDef {
        name: "bench_bf16_multi2",
        lang: Lang::Msl,
        header: MPP.into(),
        body: MULTI2_MSL.into(),
        inputs: vec!["x", "w0", "w1", "m_dim"],
        outputs: vec!["out0", "out1"],
    };
    let def3 = KernelDef {
        name: "bench_bf16_multi3",
        lang: Lang::Msl,
        header: MPP.into(),
        body: MULTI3_MSL.into(),
        inputs: vec!["x", "w0", "w1", "w2", "m_dim"],
        outputs: vec!["out0", "out1", "out2"],
    };

    let k = 2048u32;
    let max_m = 4096u32;
    let n_banks = 4usize;
    let x_buf = common::alloc_out(&b, Elem::BF16, (max_m * k) as usize);
    let w8192: Vec<_> = (0..n_banks)
        .map(|_| common::alloc_out(&b, Elem::U8, (8192 * k * 2) as usize))
        .collect();
    let w4096: Vec<_> = (0..n_banks)
        .map(|_| common::alloc_out(&b, Elem::U8, (4096 * k * 2) as usize))
        .collect();
    let w512a: Vec<_> = (0..n_banks)
        .map(|_| common::alloc_out(&b, Elem::U8, (512 * k * 2) as usize))
        .collect();
    let w512b: Vec<_> = (0..n_banks)
        .map(|_| common::alloc_out(&b, Elem::U8, (512 * k * 2) as usize))
        .collect();
    let o8192 = common::alloc_out(&b, Elem::BF16, (max_m * 8192) as usize);
    let o4096 = common::alloc_out(&b, Elem::BF16, (max_m * 4096) as usize);
    let o512a = common::alloc_out(&b, Elem::BF16, (max_m * 512) as usize);
    let o512b = common::alloc_out(&b, Elem::BF16, (max_m * 512) as usize);

    for &m in &[512u32, 2048, 4096] {
        let xv = x_buf.slice(0, u64::from(m * k));
        let o0 = o8192.slice(0, u64::from(m * 8192));
        let o1 = o4096.slice(0, u64::from(m * 4096));
        let oa = o512a.slice(0, u64::from(m * 512));
        let ob = o512b.slice(0, u64::from(m * 512));

        let time_ms = |reps: usize,
                       scale: f64,
                       f: &mut dyn FnMut(&mut <MetalBackend as Backend>::Batch, usize)|
         -> f64 {
            for _ in 0..2 {
                let mut batch = b.begin();
                f(&mut batch, 0);
                b.wait(b.commit(batch)).unwrap();
            }
            let mut ts = Vec::with_capacity(7);
            for _ in 0..7 {
                let mut batch = b.begin();
                for r in 0..reps {
                    f(&mut batch, r % n_banks);
                }
                b.wait(b.commit(batch)).unwrap();
                ts.push(b.last_batch_timing().gpu_seconds * 1e3 * scale / (reps as f64));
            }
            ts.sort_by(f64::total_cmp);
            ts[ts.len() / 2]
        };

        // 1. DeltaNet 30L: qkv(8192) + z(4096) separate vs fused multi2
        let sep_dn = time_ms(6, 30.0, &mut |batch, bi| {
            kr.n0_bf16_prefill(batch, &w8192[bi], 8192, k, &xv, m, (64, 64, 4), &o0)
                .unwrap();
            kr.n0_bf16_prefill(batch, &w4096[bi], 4096, k, &xv, m, (64, 64, 4), &o1)
                .unwrap();
        });
        let (tm, tn, nsg) = (64u32, 64u32, 4u32);
        let tg = nsg * 32;
        let hints = PipelineHints {
            threadgroup_multiple_of_simd: true,
            required_threads_per_threadgroup: Some([tg, 1, 1]),
            max_threads_per_threadgroup: Some(tg),
            persistent: false,
        };
        let p2 = b
            .pipeline_with_hints(
                &def2,
                &Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(tm as i32)),
                        ("TN", TemplateValue::Int(tn as i32)),
                        ("NSG", TemplateValue::Int(nsg as i32)),
                        ("K_DIM", TemplateValue::Int(k as i32)),
                        ("N0", TemplateValue::Int(8192)),
                        ("N1", TemplateValue::Int(4096)),
                        ("OutT", TemplateValue::Type(Elem::BF16)),
                    ],
                    inputs: &[
                        (Elem::BF16, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::BF16, Elem::BF16],
                },
                hints,
            )
            .unwrap();
        let tiles2 = 8192u32.div_ceil(tn) + 4096u32.div_ceil(tn);
        let fus_dn = time_ms(6, 30.0, &mut |batch, bi| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &p2,
                    inputs: &[
                        Arg::Buf(&xv),
                        Arg::Buf(&w8192[bi]),
                        Arg::Buf(&w4096[bi]),
                        Arg::scalar_i32(m as i32),
                    ],
                    outputs: &[&o0, &o1],
                    grid: [tiles2 * tg, m.div_ceil(tm), 1],
                    group: [tg, 1, 1],
                },
            )
            .unwrap();
        });

        // 2. QSA 10L: q(8192) + k(512) + v(512) separate vs fused multi3
        let sep_qsa = time_ms(6, 10.0, &mut |batch, bi| {
            kr.n0_bf16_prefill(batch, &w8192[bi], 8192, k, &xv, m, (64, 64, 4), &o0)
                .unwrap();
            kr.n0_bf16_prefill(batch, &w512a[bi], 512, k, &xv, m, (64, 64, 4), &oa)
                .unwrap();
            kr.n0_bf16_prefill(batch, &w512b[bi], 512, k, &xv, m, (64, 64, 4), &ob)
                .unwrap();
        });
        let p3 = b
            .pipeline_with_hints(
                &def3,
                &Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(tm as i32)),
                        ("TN", TemplateValue::Int(tn as i32)),
                        ("NSG", TemplateValue::Int(nsg as i32)),
                        ("K_DIM", TemplateValue::Int(k as i32)),
                        ("N0", TemplateValue::Int(8192)),
                        ("N1", TemplateValue::Int(512)),
                        ("N2", TemplateValue::Int(512)),
                        ("OutT", TemplateValue::Type(Elem::BF16)),
                    ],
                    inputs: &[
                        (Elem::BF16, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::BF16, Elem::BF16, Elem::BF16],
                },
                hints,
            )
            .unwrap();
        let tiles3 = 8192u32.div_ceil(tn) + 512u32.div_ceil(tn) + 512u32.div_ceil(tn);
        let fus_qsa = time_ms(6, 10.0, &mut |batch, bi| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &p3,
                    inputs: &[
                        Arg::Buf(&xv),
                        Arg::Buf(&w8192[bi]),
                        Arg::Buf(&w512a[bi]),
                        Arg::Buf(&w512b[bi]),
                        Arg::scalar_i32(m as i32),
                    ],
                    outputs: &[&o0, &oa, &ob],
                    grid: [tiles3 * tg, m.div_ceil(tm), 1],
                    group: [tg, 1, 1],
                },
            )
            .unwrap();
        });

        println!(
            "M={m:4} | DN qkv+z (30L): sep={sep_dn:6.2} ms vs fused={fus_dn:6.2} ms (delta={:+.2} ms) | QSA q+k+v (10L): sep={sep_qsa:6.2} ms vs fused={fus_qsa:6.2} ms (delta={:+.2} ms)",
            fus_dn - sep_dn,
            fus_qsa - sep_qsa,
        );
    }
}
