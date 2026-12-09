//! Synthetic M5 Max silicon microbenchmark for Inkling 2 Mini HR-NAX decode/verify shapes.
//! Uses synthetic random tensors only (zero real model weights).
//!
//! Batches multiple back-to-back invocations per command buffer (cycling disjoint weight/expert
//! slices to defeat SLC caching while keeping Apple Silicon GPU DVFS at steady-state peak clock,
//! matching a real 48-visit Inkling 2 decode/verify command buffer).
//!
//! Run with:
//! `cargo test -p hrnax-kernels --release --test bench_shapes -- --ignored --nocapture`

mod common;

use std::time::Instant;

use gpu_rt::{Backend, Elem, MetalBackend, View};
use hrnax_format::Tier;
use hrnax_kernels::{HfullGroup, HrnaxDenseLinear, HrnaxRouted, Phase, RotatedInput, WaveProj};
use hrnax_ref::SplitMix64;

const WARMUP: usize = 5;
const ITERS: usize = 30;

fn median_us(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    }
}

/// Time `reps` back-to-back invocations encoded into one command buffer (keeping M5 Max GPU clock
/// pinned at steady-state active frequency), returning median `(gpu_us_per_rep, wall_us_per_rep)`.
fn time_batched_us<F>(b: &MetalBackend, reps: usize, mut encode_rep: F) -> (f64, f64)
where
    F: FnMut(&mut <MetalBackend as Backend>::Batch, usize),
{
    for _ in 0..WARMUP {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        b.wait(b.commit(batch)).unwrap();
    }
    let mut gpu = Vec::with_capacity(ITERS);
    let mut wall = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t0 = Instant::now();
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        let stats = b.wait(b.commit(batch)).unwrap();
        wall.push(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        gpu.push(stats.gpu_seconds * 1e6 / reps as f64);
    }
    (median_us(gpu), median_us(wall))
}

fn make_fast_dense(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    k: u32,
    n: u32,
) -> HrnaxDenseLinear<MetalBackend> {
    let w_bytes_len = n as usize * tier.row_bytes(k) as usize;
    let mut w_bytes = vec![0u8; w_bytes_len];
    for chunk in w_bytes.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    let s_bytes: Vec<u8> = (0..n as usize)
        .flat_map(|i| half::f16::from_f32(0.004 + 0.0001 * (i % 16) as f32).to_le_bytes())
        .collect();
    let su_bytes: Vec<u8> = (0..k as usize)
        .flat_map(|i| {
            let v = if i.is_multiple_of(2) { 1.0f32 } else { -1.0f32 };
            half::f16::from_f32(v).to_le_bytes()
        })
        .collect();
    let lin = HrnaxDenseLinear {
        w: common::upload_bytes(b, Elem::U8, &w_bytes),
        s: common::upload_bytes(b, Elem::F16, &s_bytes),
        su: common::upload_bytes(b, Elem::F16, &su_bytes),
        in_features: k,
        out_features: n,
        tier,
    };
    lin.check().unwrap();
    lin
}

fn make_fast_bank(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    experts: u32,
    hidden: u32,
    inter: u32,
) -> hrnax_kernels::HrnaxExpertBank<MetalBackend> {
    let e = experts as usize;
    let h = hidden as usize;
    let i = inter as usize;
    let gu_len = e * 2 * i * tier.row_bytes(hidden) as usize;
    let dn_len = e * h * tier.row_bytes(inter) as usize;
    let mut gu_w = vec![0u8; gu_len];
    let mut dn_w = vec![0u8; dn_len];
    for c in gu_w.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    for c in dn_w.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    let f16_const = |len: usize, val: f32| -> Vec<u8> {
        let b2 = half::f16::from_f32(val).to_le_bytes();
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            out.extend_from_slice(&b2);
        }
        out
    };
    let bank = hrnax_kernels::HrnaxExpertBank {
        experts,
        hidden,
        inter,
        tier,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: common::upload_bytes(b, Elem::U8, &gu_w),
        gate_up_s: common::upload_bytes(b, Elem::F16, &f16_const(e * 2 * i, 0.005)),
        gate_up_su: common::upload_bytes(b, Elem::F16, &f16_const(h, 1.0)),
        down_w: common::upload_bytes(b, Elem::U8, &dn_w),
        down_s: common::upload_bytes(b, Elem::F16, &f16_const(e * h, 0.005)),
        down_su: common::upload_bytes(b, Elem::F16, &f16_const(e * i, 1.0)),
    };
    bank.check().unwrap();
    bank
}

fn make_ids_with_distinct(
    rows: u32,
    topk: u32,
    distinct: u32,
    experts: u32,
    offset: u32,
) -> (Vec<u32>, Vec<f32>) {
    assert!(distinct >= topk && distinct <= experts);
    let mut ids = Vec::with_capacity((rows * topk) as usize);
    let mut wts = Vec::with_capacity((rows * topk) as usize);
    let span = distinct - topk;
    for r in 0..rows {
        let base = if rows == 1 {
            0
        } else {
            (r * span) / (rows - 1)
        };
        for k in 0..topk {
            ids.push((offset + base + k) % experts);
            wts.push(1.0 / topk as f32);
        }
    }
    let mut uniq = ids.clone();
    uniq.sort_unstable();
    uniq.dedup();
    assert_eq!(
        uniq.len() as u32,
        distinct,
        "distinct expert count mismatch"
    );
    (ids, wts)
}

#[test]
#[ignore = "synthetic M5 Max timing microbench; run with --release -- --ignored --nocapture"]
fn bench_inkling2_shapes_m5_max() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xB34C_4350);

    println!(
        "\n=== HR-NAX H3.5 Synthetic M5 Max Microbench (device={}, hw={:?}, steady-state batched, {} warmup / {} iters median) ===",
        b.caps().device_name,
        runner.hw_class(),
        WARMUP,
        ITERS
    );

    // -------------------------------------------------------------------------
    // 1. Attention 5-proj wave: q(3072) + r(384) + gate(3072) + k(1024) + v(1024), K=2304
    // Allocate 6 copies (118.5 MB > SLC) and cycle across 18 reps/batch -> true DRAM streaming!
    // -------------------------------------------------------------------------
    let k = 2304u32;
    let wave_ns = [3072u32, 384, 3072, 1024, 1024];
    let n_copies = 6usize;
    let wave_copies: Vec<Vec<HrnaxDenseLinear<MetalBackend>>> = (0..n_copies)
        .map(|_| {
            wave_ns
                .iter()
                .map(|&n| make_fast_dense(&b, &mut rng, Tier::T8, k, n))
                .collect()
        })
        .collect();
    let x_in_all: Vec<View<MetalBackend>> = (0..3)
        .map(|_| {
            let raw = common::rand_normal_f32(&mut rng, 16 * k as usize, 0.8);
            common::upload_f32(&b, Elem::F32, &raw)
        })
        .collect();
    let x_rots: Vec<_> = (0..3)
        .map(|_| common::alloc_out(&b, Elem::F16, 16 * k as usize))
        .collect();
    let cs: Vec<_> = (0..3)
        .map(|_| common::alloc_out(&b, Elem::F32, 16))
        .collect();
    let wave_outs: Vec<_> = wave_ns
        .iter()
        .map(|&n| common::alloc_out(&b, Elem::F32, 16 * n as usize))
        .collect();

    // Wake GPU DVFS to steady-state active clock before timing Section 1.
    {
        let xr = x_rots[0].slice(0, 8 * u64::from(k));
        let c = cs[0].slice(0, 8);
        let y0 = wave_outs[0].slice(0, 8 * u64::from(wave_ns[0]));
        let _ = time_batched_us(&b, 18, |batch, rep| {
            runner
                .project_prerotated(
                    batch,
                    &wave_copies[rep % n_copies][0],
                    RotatedInput { x_rot: &xr, c: &c },
                    8,
                    Phase::Decode,
                    &y0,
                )
                .unwrap();
        });
    }

    println!(
        "\n--- 1. Attention 5-proj wave (K=2304, N=[3072,384,3072,1024,1024], 19.76 MB/wave, 6 copies=119 MB DRAM) ---"
    );
    for &m in &[1u32, 8] {
        let xq = x_in_all[0].slice(0, u64::from(m) * u64::from(k));
        let xk = x_in_all[1].slice(0, u64::from(m) * u64::from(k));
        let xv = x_in_all[2].slice(0, u64::from(m) * u64::from(k));
        let rq = x_rots[0].slice(0, u64::from(m) * u64::from(k));
        let rk = x_rots[1].slice(0, u64::from(m) * u64::from(k));
        let rv = x_rots[2].slice(0, u64::from(m) * u64::from(k));
        let cq = cs[0].slice(0, u64::from(m));
        let ck = cs[1].slice(0, u64::from(m));
        let cv = cs[2].slice(0, u64::from(m));
        let ys: Vec<_> = wave_ns
            .iter()
            .enumerate()
            .map(|(i, &n)| wave_outs[i].slice(0, u64::from(m) * u64::from(n)))
            .collect();
        let reps = 18usize;

        let (seq_1g, seq_1g_w) = time_batched_us(&b, reps, |batch, rep| {
            let lins = &wave_copies[rep % n_copies];
            runner
                .hfull_only(batch, &xq, &lins[0].su, m, k, &rq, &cq)
                .unwrap();
            let rot = RotatedInput { x_rot: &rq, c: &cq };
            for i in 0..5 {
                runner
                    .project_prerotated(batch, &lins[i], rot, m, Phase::Decode, &ys[i])
                    .unwrap();
            }
        });
        let (fused_1g, fused_1g_w) = time_batched_us(&b, reps, |batch, rep| {
            let lins = &wave_copies[rep % n_copies];
            runner
                .hfull_only(batch, &xq, &lins[0].su, m, k, &rq, &cq)
                .unwrap();
            let rot = RotatedInput { x_rot: &rq, c: &cq };
            let projs: Vec<_> = (0..5)
                .map(|i| WaveProj {
                    lin: &lins[i],
                    rot,
                    out: &ys[i],
                })
                .collect();
            runner
                .project_wave_prerotated(batch, &projs, m, Phase::Decode)
                .unwrap();
        });
        let (seq_3g, seq_3g_w) = time_batched_us(&b, reps, |batch, rep| {
            let lins = &wave_copies[rep % n_copies];
            runner
                .hfull_only(batch, &xq, &lins[0].su, m, k, &rq, &cq)
                .unwrap();
            runner
                .hfull_only(batch, &xk, &lins[3].su, m, k, &rk, &ck)
                .unwrap();
            runner
                .hfull_only(batch, &xv, &lins[4].su, m, k, &rv, &cv)
                .unwrap();
            let rots = [
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rk, c: &ck },
                RotatedInput { x_rot: &rv, c: &cv },
            ];
            for i in 0..5 {
                runner
                    .project_prerotated(batch, &lins[i], rots[i], m, Phase::Decode, &ys[i])
                    .unwrap();
            }
        });
        let (fused_3g, fused_3g_w) = time_batched_us(&b, reps, |batch, rep| {
            let lins = &wave_copies[rep % n_copies];
            let gs = [
                HfullGroup {
                    x: &xq,
                    su_inv: &lins[0].su,
                    x_rot_out: &rq,
                    c_out: &cq,
                },
                HfullGroup {
                    x: &xk,
                    su_inv: &lins[3].su,
                    x_rot_out: &rk,
                    c_out: &ck,
                },
                HfullGroup {
                    x: &xv,
                    su_inv: &lins[4].su,
                    x_rot_out: &rv,
                    c_out: &cv,
                },
            ];
            runner.hfull_only_batch(batch, &gs, m, k).unwrap();
            let rots = [
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rk, c: &ck },
                RotatedInput { x_rot: &rv, c: &cv },
            ];
            let projs: Vec<_> = (0..5)
                .map(|i| WaveProj {
                    lin: &lins[i],
                    rot: rots[i],
                    out: &ys[i],
                })
                .collect();
            runner
                .project_wave_prerotated(batch, &projs, m, Phase::Decode)
                .unwrap();
        });
        let (nax_3g, _) = time_batched_us(&b, reps, |batch, rep| {
            let lins = &wave_copies[rep % n_copies];
            let gs = [
                HfullGroup {
                    x: &xq,
                    su_inv: &lins[0].su,
                    x_rot_out: &rq,
                    c_out: &cq,
                },
                HfullGroup {
                    x: &xk,
                    su_inv: &lins[3].su,
                    x_rot_out: &rk,
                    c_out: &ck,
                },
                HfullGroup {
                    x: &xv,
                    su_inv: &lins[4].su,
                    x_rot_out: &rv,
                    c_out: &cv,
                },
            ];
            runner.hfull_only_batch(batch, &gs, m, k).unwrap();
            let rots = [
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rq, c: &cq },
                RotatedInput { x_rot: &rk, c: &ck },
                RotatedInput { x_rot: &rv, c: &cv },
            ];
            for i in 0..5 {
                runner
                    .project_prerotated(batch, &lins[i], rots[i], m, Phase::Prefill, &ys[i])
                    .unwrap();
            }
        });
        let bytes_mb = 8576.0 * 2304.0 / 1e6;
        println!(
            "  M={m}: 1-grp seq={seq_1g:5.1} (wall={seq_1g_w:5.1}) -> fused={fused_1g:5.1} (wall={fused_1g_w:5.1}) us ({:5.1} GB/s)",
            bytes_mb / (fused_1g * 1e-3),
        );
        println!(
            "       3-grp seq={seq_3g:5.1} (wall={seq_3g_w:5.1}) -> fused={fused_3g:5.1} (wall={fused_3g_w:5.1}) us ({:5.1} GB/s) | 3-grp NAX-5x={nax_3g:5.1} us",
            bytes_mb / (fused_3g * 1e-3),
        );
    }

    // -------------------------------------------------------------------------
    // 2. Single dense T8 shapes: SIMD hoisted vs NAX TM=8 + 0-ULP check for NAX TM=8
    // -------------------------------------------------------------------------
    println!("\n--- 2. Single Dense T8 (DRAM streaming): Hoisted SIMD vs NAX (TM=8, TN=64) ---");
    for &(name, k_dim, n_dim, copies, reps) in &[
        ("q/gate 2304->3072  ", 2304u32, 3072u32, 16usize, 32usize),
        ("k/v    2304->1024  ", 2304, 1024, 32, 32),
        ("o_proj 3072->2304  ", 3072, 2304, 16, 32),
        ("head   2304->201024", 2304, 201024, 1, 4),
    ] {
        let lins: Vec<_> = (0..copies)
            .map(|_| make_fast_dense(&b, &mut rng, Tier::T8, k_dim, n_dim))
            .collect();
        let (x_rot_all, c_all, _) = common::make_rotated_input_f16(&b, &mut rng, 16, k_dim);
        let y_all = common::alloc_out(&b, Elem::F32, 16 * n_dim as usize);

        // Check NAX TM=8 row-0 0-ULP invariance across M=1, 2, 4, 7, 8.
        let mut nax_m1_row0: Option<Vec<u8>> = None;
        let mut nax_0ulp_1_8 = true;
        for &m in &[1u32, 2, 4, 7, 8] {
            let xr = x_rot_all.slice(0, u64::from(m) * u64::from(k_dim));
            let c = c_all.slice(0, u64::from(m));
            let y = y_all.slice(0, u64::from(m) * u64::from(n_dim));
            let mut batch = b.begin();
            runner
                .project_prerotated(
                    &mut batch,
                    &lins[0],
                    RotatedInput { x_rot: &xr, c: &c },
                    m,
                    Phase::Prefill,
                    &y,
                )
                .unwrap();
            b.wait(b.commit(batch)).unwrap();
            let r0 = common::read_raw(&b, &y)[..n_dim as usize * 4].to_vec();
            if let Some(ref base) = nax_m1_row0 {
                if &r0 != base {
                    nax_0ulp_1_8 = false;
                }
            } else {
                nax_m1_row0 = Some(r0);
            }
        }

        let bytes = f64::from(k_dim) * f64::from(n_dim);
        for &m in &[1u32, 8] {
            let xr = x_rot_all.slice(0, u64::from(m) * u64::from(k_dim));
            let c = c_all.slice(0, u64::from(m));
            let y = y_all.slice(0, u64::from(m) * u64::from(n_dim));
            let rot = RotatedInput { x_rot: &xr, c: &c };
            let (simd_us, _) = time_batched_us(&b, reps, |batch, rep| {
                runner
                    .project_prerotated(batch, &lins[rep % copies], rot, m, Phase::Decode, &y)
                    .unwrap();
            });
            let (nax_us, _) = time_batched_us(&b, reps, |batch, rep| {
                runner
                    .project_prerotated(batch, &lins[rep % copies], rot, m, Phase::Prefill, &y)
                    .unwrap();
            });
            println!(
                "  {name} M={m}: SIMD={simd_us:6.1} us ({:5.1} GB/s) | NAX-TM8={nax_us:6.1} us ({:5.1} GB/s) | NAX M1..8 0-ULP={nax_0ulp_1_8}",
                bytes / (simd_us * 1e3),
                bytes / (nax_us * 1e3),
            );
        }
    }

    // -------------------------------------------------------------------------
    // 3. Routed T4 MoE full chain: E=128, topk=8, H=2304, I=1152 (510 MB bank, cycling expert offsets!)
    // -------------------------------------------------------------------------
    println!(
        "\n--- 3. Routed T4 MoE (E=128, topk=8, H=2304, I=1152, softcap 4/25, cycling experts across 510 MB DRAM) ---"
    );
    let (experts, hidden, inter, topk) = (128u32, 2304u32, 1152u32, 8u32);
    let bank = make_fast_bank(&b, &mut rng, Tier::T4, experts, hidden, inter);
    let x_moe_raw = common::rand_normal_f32(&mut rng, 16 * hidden as usize, 0.8);
    let x_moe_dev = common::upload_f32(&b, Elem::F32, &x_moe_raw);
    let x_moe_rot = common::alloc_out(&b, Elem::F16, 16 * hidden as usize);
    let c_moe = common::alloc_out(&b, Elem::F32, 16);
    let out_moe = common::alloc_out(&b, Elem::F32, 16 * hidden as usize);

    {
        let mut batch = b.begin();
        runner
            .hfull_only(
                &mut batch,
                &x_moe_dev,
                &bank.gate_up_su,
                16,
                hidden,
                &x_moe_rot,
                &c_moe,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
    }

    for &(m, distinct, reps) in &[(1u32, 8u32, 16usize), (8, 32, 8), (8, 48, 8), (8, 64, 8)] {
        // Pre-build `reps` routing tables shifted across the 128-expert bank so every rep streams fresh DRAM weights.
        let id_sets: Vec<_> = (0..reps)
            .map(|r| {
                let off = ((r as u32) * distinct) % experts;
                let (ids_h, wts_h) = make_ids_with_distinct(m, topk, distinct, experts, off);
                (
                    common::upload_u32(&b, &ids_h),
                    common::upload_f32(&b, Elem::F32, &wts_h),
                )
            })
            .collect();
        let x_s = x_moe_dev.slice(0, u64::from(m) * u64::from(hidden));
        let xr_s = x_moe_rot.slice(0, u64::from(m) * u64::from(hidden));
        let c_s = c_moe.slice(0, u64::from(m));
        let y_s = out_moe.slice(0, u64::from(m) * u64::from(hidden));

        let (full_us, full_wall) = time_batched_us(&b, reps, |batch, rep| {
            let (ref ids_dev, ref wts_dev) = id_sets[rep];
            let call = HrnaxRouted {
                x: &x_s,
                rows: m,
                ids: ids_dev,
                weights: wts_dev,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &y_s,
            };
            runner.routed(batch, &bank, &call, Phase::Decode).unwrap();
        });
        let (prerot_us, _) = time_batched_us(&b, reps, |batch, rep| {
            let (ref ids_dev, ref wts_dev) = id_sets[rep];
            runner
                .routed_prerotated(
                    batch,
                    &bank,
                    RotatedInput {
                        x_rot: &xr_s,
                        c: &c_s,
                    },
                    m,
                    ids_dev,
                    wts_dev,
                    topk,
                    4.0,
                    25.0,
                    Phase::Decode,
                    &y_s,
                )
                .unwrap();
        });
        let tail_dev = common::alloc_out(&b, Elem::F32, 3 * hidden as usize);
        let cw_dev = common::alloc_out(&b, Elem::F32, 4 * hidden as usize);
        let resid_dev = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
        let pend_dev = common::alloc_out(&b, Elem::F32, m as usize * hidden as usize);
        let conv_div = (5.0f64).sqrt() as f32;
        let (fused_conv_us, _) = time_batched_us(&b, reps, |batch, rep| {
            let (ref ids_dev, ref wts_dev) = id_sets[rep];
            let sl = hrnax_kernels::MoeConvSlice {
                row_off: 0,
                rows: m,
                tail: &tail_dev,
                conv_w: &cw_dev,
                resid: &resid_dev,
                pending: Some(&pend_dev),
                conv_src: None,
                out: &y_s,
                conv_k: 4,
                conv_div,
            };
            runner
                .routed_decode_fused_conv(
                    batch,
                    &bank,
                    RotatedInput {
                        x_rot: &xr_s,
                        c: &c_s,
                    },
                    m,
                    ids_dev,
                    wts_dev,
                    topk,
                    4.0,
                    25.0,
                    None,
                    &[sl],
                )
                .unwrap();
        });
        let weight_bytes = f64::from(distinct) * (3.0 * f64::from(hidden) * f64::from(inter) * 0.5);
        let logical_weights = f64::from(m * topk) * 3.0 * f64::from(hidden) * f64::from(inter);
        println!(
            "  M={m} D={distinct:2}: full={full_us:5.1} us (wall={full_wall:5.1} us) | prerot={prerot_us:5.1} us | fused_conv={fused_conv_us:5.1} us | unique_wt={:5.1} MB -> {:5.1} GB/s | {:5.0} Gw/s",
            weight_bytes / 1e6,
            weight_bytes / (fused_conv_us * 1e3),
            logical_weights / (fused_conv_us * 1e3),
        );
    }
    println!();
}
