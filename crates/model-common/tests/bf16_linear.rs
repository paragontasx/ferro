//! `hrnax-n-dense`: the exact BF16 linear (`model_common::linear::Bf16Linear`) — loading from a weight
//! source, F32 inputs rounded to the activation type, the fused decode wave, prefill, and 0-ULP
//! decode == verify (M=1 == M=8 == M=16).

#![cfg(target_os = "macos")]

mod common;

use std::sync::Arc;

use common::*;
use gpu_rt::Elem;
use hrnax_kernels::{HwClass, Phase};
use hrnax_ref::native::{bf16_round_f64, matmul_dense_f64};
use model_common::linear::Bf16Linear;
use model_common::{ModelError, Uploader};
use safetensors_mmap::Dtype;

const K: u32 = 256;
/// q, r, gate, k, v widths scaled down (multiples of 16 and one partial tile).
const NS: [u32; 5] = [192, 48, 192, 64, 72];

fn weights(seed: u64, n: u32) -> Vec<f32> {
    inputs(seed, n as usize, K as usize, Elem::BF16, 0.05)
}

fn oracle(x: &[f32], w: &[f32], rows: usize, n: usize, act: Elem) -> Vec<f64> {
    let xr: Vec<f64> = x
        .iter()
        .map(|&v| match act {
            Elem::BF16 => bf16_round_f64(f64::from(v)),
            Elem::F16 => f64::from(as_elem(Elem::F16, v)),
            _ => f64::from(v),
        })
        .collect();
    let wf: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    matmul_dense_f64(&xr, &wf, rows, n, K as usize)
}

fn rel(got: &[f32], want: &[f64]) -> f64 {
    let (mut e, mut r) = (0.0f64, 0.0f64);
    for (&g, &w) in got.iter().zip(want) {
        e += (f64::from(g) - w).powi(2);
        r += w * w;
    }
    (e / r.max(1e-30)).sqrt()
}

#[test]
fn load_refuses_non_bf16_and_bad_shapes() {
    let b = backend();
    let up = Uploader::new(Arc::clone(&b));
    let mut src = MemSource::default();
    src.put_plain("a.weight", Dtype::F16, &[16, K as u64], &weights(1, 16));
    src.put_plain("b.weight", Dtype::BF16, &[16, K as u64], &weights(2, 16));
    src.put_plain("c.weight", Dtype::BF16, &[16, 200], &vec![0.0; 16 * 200]);
    assert!(Bf16Linear::load(&src, &up, "a", K, 16).is_err());
    assert!(Bf16Linear::load(&src, &up, "b", K, 16).is_ok());
    assert!(Bf16Linear::load(&src, &up, "b", K, 32).is_err());
    assert!(Bf16Linear::load(&src, &up, "c", 200, 16).is_err());
    assert!(matches!(
        Bf16Linear::load(&src, &up, "missing", K, 16),
        Err(ModelError::MissingWeight(_))
    ));
}

#[test]
fn wave_matches_oracle_and_decode_equals_verify() {
    let b = backend();
    let cx = cx();
    let up = Uploader::new(Arc::clone(&b));
    let mut src = MemSource::default();
    let ws: Vec<Vec<f32>> = NS
        .iter()
        .enumerate()
        .map(|(i, &n)| weights(10 + i as u64, n))
        .collect();
    for (i, &n) in NS.iter().enumerate() {
        src.put_plain(
            &format!("p{i}.weight"),
            Dtype::BF16,
            &[u64::from(n), u64::from(K)],
            &ws[i],
        );
    }
    for act in [Elem::BF16, Elem::F16, Elem::F32] {
        let lins: Vec<Bf16Linear<B>> = (0..NS.len())
            .map(|i| {
                let mut l = Bf16Linear::load(&src, &up, &format!("p{i}"), K, NS[i]).unwrap();
                l.act = act;
                l
            })
            .collect();
        // F32 inputs: q/r/gate share x0; k gets x1; v gets x2 (as Inkling's attention groups).
        let xh: Vec<Vec<f32>> = (0..3)
            .map(|j| inputs(100 + j, 16, K as usize, Elem::F32, 0.9))
            .collect();
        let xv: Vec<V> = xh.iter().map(|x| upload_f32_as(&b, Elem::F32, x)).collect();
        let x_of = |i: usize| [0usize, 0, 0, 1, 2][i];
        let mut m1: Vec<Vec<u8>> = vec![Vec::new(); NS.len()];
        for m in [1u32, 8, 16] {
            let outs: Vec<V> = NS
                .iter()
                .map(|&n| zeros(&b, Elem::F32, (m * n) as usize))
                .collect();
            let xm: Vec<V> = xv.iter().map(|x| x.slice(0, u64::from(m * K))).collect();
            run(&b, |batch| {
                let calls: Vec<_> = (0..NS.len())
                    .map(|i| (&lins[i], &xm[x_of(i)], &outs[i]))
                    .collect();
                Bf16Linear::apply_wave(&cx, batch, &calls, m, Phase::Decode).unwrap();
            });
            for i in 0..NS.len() {
                let got = read_f32(&b, &outs[i]);
                let want = oracle(
                    &xh[x_of(i)][..(m * K) as usize],
                    &ws[i],
                    m as usize,
                    NS[i] as usize,
                    act,
                );
                let r = rel(&got, &want);
                assert!(r <= 1e-6, "{act:?} M={m} proj {i}: rel {r:.3e}");
                let bytes = read_bytes(&b, &outs[i]);
                if m == 1 {
                    m1[i] = bytes;
                } else {
                    assert_eq!(
                        &bytes[..m1[i].len()],
                        &m1[i][..],
                        "{act:?} proj {i}: 0-ULP M=1 vs M={m}"
                    );
                }
            }
            // A single `apply` is the same bytes as the fused wave.
            let one = zeros(&b, Elem::F32, (m * NS[3]) as usize);
            run(&b, |batch| {
                lins[3]
                    .apply(&cx, batch, &xm[1], m, Phase::Decode, &one)
                    .unwrap()
            });
            assert_eq!(
                read_bytes(&b, &one),
                read_bytes(&b, &outs[3]),
                "{act:?} M={m}: apply == wave"
            );
        }
    }
}

#[test]
fn prefill_sees_the_activation_precision_and_matches_oracle() {
    let b = backend();
    let cx = cx();
    if cx.hrnax().unwrap().hw_class() != HwClass::Nax {
        return;
    }
    let up = Uploader::new(Arc::clone(&b));
    let mut src = MemSource::default();
    let w = weights(7, 192);
    src.put_plain("q.weight", Dtype::BF16, &[192, u64::from(K)], &w);
    let mut l = Bf16Linear::load(&src, &up, "q", K, 192).unwrap();
    assert_eq!(l.act, Elem::F16, "default activation precision");
    let rows = 80u32;
    let x = inputs(9, rows as usize, K as usize, Elem::F32, 0.9);
    let xv = upload_f32_as(&b, Elem::F32, &x);
    for act in [Elem::BF16, Elem::F16, Elem::F32] {
        l.act = act;
        let out = zeros(&b, Elem::F32, (rows * 192) as usize);
        run(&b, |batch| {
            l.apply(&cx, batch, &xv, rows, Phase::Prefill, &out)
                .unwrap()
        });
        let r = rel(
            &read_f32(&b, &out),
            &oracle(&x, &w, rows as usize, 192, act),
        );
        assert!(r <= 1e-6, "prefill {act:?} rel {r:.3e}");
        // Prefill and decode see the same input values: rows agree to FP32 summation order.
        let dec = zeros(&b, Elem::F32, (rows * 192) as usize);
        run(&b, |batch| {
            l.apply(&cx, batch, &xv, rows, Phase::Decode, &dec).unwrap()
        });
        let rd = rel(
            &read_f32(&b, &dec),
            &oracle(&x, &w, rows as usize, 192, act),
        );
        assert!(rd <= 1e-6, "decode {act:?} rel {rd:.3e}");
    }
}

#[test]
fn v3_pack_bf16_attention_loads_and_matches_oracle() {
    use hrnax_format::testkit::{tiny_n0_layout, write_tiny_inkling_v3_pack};
    use hrnax_format::{AttnTier, HrnaxPack};

    let b = backend();
    let cx = cx();
    let up = Uploader::new(Arc::clone(&b));
    let dir = tempfile::tempdir().unwrap();
    let mut layout = tiny_n0_layout();
    for l in 0..18 {
        layout.attn_tiers[l] = AttnTier::Bf16;
    }
    let projs = ["wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "wo_ud"];
    // Fill every BF16 attention weight with distinct finite values.
    let mut seed = 1000u64;
    write_tiny_inkling_v3_pack(dir.path(), &layout, |ts| {
        for t in ts.iter_mut() {
            if t.dtype == "BF16"
                && projs
                    .iter()
                    .any(|p| t.name.ends_with(&format!("attn.{p}.weight")))
            {
                let n = t.bytes.len() / 2;
                seed += 1;
                let vals = inputs(seed, 1, n, Elem::BF16, 0.05);
                t.bytes = gpu_rt::elem::host::encode_f32(Elem::BF16, &vals);
            }
        }
    });
    let hp = HrnaxPack::open(dir.path()).expect("v3 pack with BF16 attention admits");
    let cfg = hp.config().expect("config");
    for l in 0..24u32 {
        let want = if l < 18 { AttnTier::Bf16 } else { AttnTier::T8 };
        assert_eq!(cfg.attn_tier(l), Some(want), "layer {l}");
    }
    for l in [0u32, 7, 17] {
        for p in projs {
            let base = format!("model.llm.layers.{l}.attn.{p}");
            let lin = Bf16Linear::from_pack(&up, &hp, &base).unwrap();
            let (k, n) = (lin.in_features(), lin.out_features());
            let g = hp.dense_bf16(&base).unwrap();
            let w = gpu_rt::elem::host::decode_f32(Elem::BF16, hp.bytes(g.w));
            for m in [1u32, 8] {
                let x = inputs(77 + u64::from(m), m as usize, k as usize, Elem::F32, 0.9);
                let xv = upload_f32_as(&b, Elem::F32, &x);
                let out = zeros(&b, Elem::F32, (m * n) as usize);
                run(&b, |batch| {
                    lin.apply(&cx, batch, &xv, m, Phase::Decode, &out).unwrap()
                });
                // Default activation precision: F16.
                let xr: Vec<f64> = x
                    .iter()
                    .map(|&v| f64::from(as_elem(Elem::F16, v)))
                    .collect();
                let wf: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
                let want = matmul_dense_f64(&xr, &wf, m as usize, n as usize, k as usize);
                let r = rel(&read_f32(&b, &out), &want);
                assert!(r <= 1e-6, "{base} M={m}: rel {r:.3e}");
            }
        }
    }
    // A T8 layer has no BF16 group.
    assert!(matches!(
        Bf16Linear::from_pack(&up, &hp, "model.llm.layers.20.attn.wq_du"),
        Err(ModelError::MissingWeight(_))
    ));
}
