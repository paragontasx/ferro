//! Synthetic Inkling 2 Mini M5 Max microbenchmark for HR-NAX Speed v1 & Shared N1 kernels:
//! - Zipf head (`16,384 T8 / 184,640 T4`, `K=2304`, `V=201,024`) vs `T8` head (`M=1, 8`)
//! - T4 5-way attention decode wave vs sequential `project_prerotated` (`M=1, 8`)
//! - BF16 6-way attention + `attn_sink_proj` wave vs 5-way + separate `sink` (`M=1, 8`)
//! - Register-fused `t4_moe_prefill_gumid + hfull_rot_f32` (`M=512, topk=8, E=128, H=2304, I=1152`)
//! - NVFP4 & MXFP8 MoE prefill baseline/N1-A timing (`M=512, topk=8, E=128, H=2304, I=1152`)
//!
//! Run on a quiet M5 Max:
//! `cargo test -p hrnax-kernels --release --test bench_speed -- --ignored --nocapture`

mod common;

use std::time::Instant;

use common::n0::{NativeHost, rand_native};
use gpu_rt::{Backend, Elem, MetalBackend};
use hrnax_format::Tier;
use hrnax_kernels::n0::{N0PrefillCfg, NativeFmt};
use hrnax_kernels::routed::choose_prefill_nax_tile;
use hrnax_kernels::{
    Bf16DenseLinear, Bf16Proj, HrnaxDenseLinear, HrnaxExpertBank, HrnaxRouted, HrnaxZipfHead,
    NATIVE_PREFILL_64X64_CFG, NATIVE_PREFILL_CFG, Phase, RotatedInput, WaveProj, sort_slots,
};
use hrnax_ref::SplitMix64;

const WARMUP: usize = 5;
const ITERS: usize = 25;
const H: u32 = 2304;
const I: u32 = 1152;
const E: u32 = 128;
const TOPK: u32 = 8;
const V: u32 = 201_024;
const N8: u32 = 16_384;

fn median_us(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    }
}

fn time_us<F>(b: &MetalBackend, reps: usize, mut encode_rep: F) -> f64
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
    for _ in 0..ITERS {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        let stats = b.wait(b.commit(batch)).unwrap();
        gpu.push(stats.gpu_seconds * 1e6 / reps as f64);
    }
    median_us(gpu)
}

fn make_dense(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    k: u32,
    n: u32,
) -> HrnaxDenseLinear<MetalBackend> {
    let mut wb = vec![0u8; n as usize * tier.row_bytes(k) as usize];
    for c in wb.chunks_mut(8) {
        c.copy_from_slice(&rng.next_u64().to_le_bytes()[..c.len()]);
    }
    let sb = [0x00u8, 0x3Cu8].repeat(n as usize);
    let sub = [0x00u8, 0x3Cu8].repeat(k as usize);
    HrnaxDenseLinear {
        w: common::upload_bytes(b, Elem::U8, &wb),
        s: common::upload_bytes(b, Elem::F16, &sb),
        su: common::upload_bytes(b, Elem::F16, &sub),
        in_features: k,
        out_features: n,
        tier,
    }
}

#[test]
#[ignore = "synthetic Inkling 2 Mini M5 Max kernel bench for S2/N1-A/N1-B; run with --release -- --ignored --nocapture"]
fn bench_speed_and_n1_prefill() {
    if cfg!(debug_assertions) {
        println!("refused: run with --release");
        return;
    }
    let b = common::backend();
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x5350_4545_4432_3032);
    let t0 = Instant::now();

    // 1. Output Head: Zipf (16,384 T8 / 184,640 T4) vs T8 (201,024 T8)
    let t8_head = make_dense(&b, &mut rng, Tier::T8, H, V);
    let perm: Vec<u32> = (0..V).collect();
    let zipf = HrnaxZipfHead {
        w_t8: make_dense(&b, &mut rng, Tier::T8, H, N8).w,
        s_t8: make_dense(&b, &mut rng, Tier::T8, H, N8).s,
        w_t4: make_dense(&b, &mut rng, Tier::T4, H, V - N8).w,
        s_t4: make_dense(&b, &mut rng, Tier::T4, H, V - N8).s,
        su: t8_head.su.clone(),
        vocab_perm: common::upload_u32(&b, &perm),
        in_features: H,
        vocab_size: V,
        t8_rows: N8,
        t4_rows: V - N8,
        tail_codec: hrnax_format::BaseExpertCodec::T4,
    };
    let xr = common::upload_bytes(&b, Elem::F16, &vec![0u8; 16 * H as usize * 2]);
    let cr = common::upload_f32(&b, Elem::F32, &[0.0; 16]);
    let out_logits = common::alloc_out(&b, Elem::F32, 16 * V as usize);

    for &m in &[1u32, 8] {
        let xs = xr.slice(0, u64::from(m * H));
        let cs = cr.slice(0, u64::from(m));
        let outs = out_logits.slice(0, u64::from(m * V));
        let rot = RotatedInput { x_rot: &xs, c: &cs };
        let t_t8 = time_us(&b, 4, |batch, _| {
            kr.project_prerotated_softcap(batch, &t8_head, rot, m, V, 30.0, &outs)
                .unwrap();
        });
        let t_zipf = time_us(&b, 4, |batch, _| {
            kr.project_zipf_head_prerotated(batch, &zipf, rot, m, Phase::Decode, V, 30.0, &outs)
                .unwrap();
        });
        println!(
            "[head] M={m}: T8={t_t8:.1} us | Zipf16K/185K={t_zipf:.1} us ({:.2}x)",
            t_t8 / t_zipf
        );
    }

    // 2. T4 5-way wave (Inkling attn: q=2304, k=1024, v=1024, r=1536, g=2304) vs sequential
    let attn_ns = [2304u32, 1024, 1024, 1536, 2304];
    let t4_lins: Vec<_> = attn_ns
        .iter()
        .map(|&n| make_dense(&b, &mut rng, Tier::T4, H, n))
        .collect();
    let t4_outs: Vec<_> = attn_ns
        .iter()
        .map(|&n| common::alloc_out(&b, Elem::F16, 16 * n as usize))
        .collect();
    for &m in &[1u32, 8] {
        let xs = xr.slice(0, u64::from(m * H));
        let cs = cr.slice(0, u64::from(m));
        let rot = RotatedInput { x_rot: &xs, c: &cs };
        let seq = time_us(&b, 8, |batch, _| {
            for (i, lin) in t4_lins.iter().enumerate() {
                let o = t4_outs[i].slice(0, u64::from(m * lin.out_features));
                kr.project_prerotated(batch, lin, rot, m, Phase::Decode, &o)
                    .unwrap();
            }
        });
        let wave = time_us(&b, 8, |batch, _| {
            let os: Vec<_> = t4_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| t4_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps: Vec<_> = t4_lins
                .iter()
                .zip(os.iter())
                .map(|(lin, o)| WaveProj { lin, rot, out: o })
                .collect();
            kr.project_wave_prerotated(batch, &ps, m, Phase::Decode)
                .unwrap();
        });
        println!(
            "[t4_attn_wave] M={m}: seq={seq:.1} us | 5-way={wave:.1} us ({:.2}x)",
            seq / wave
        );
    }

    // 3. BF16 6-way (N1-B: 5 attn + sink) vs 5-way + 1-way
    let mut bf_ns = attn_ns.to_vec();
    bf_ns.push(24);
    let bf_lins: Vec<_> = bf_ns
        .iter()
        .map(|&n| Bf16DenseLinear {
            w: common::upload_bytes(&b, Elem::U8, &vec![0u8; n as usize * H as usize * 2]),
            in_features: H,
            out_features: n,
        })
        .collect();
    let bf_outs: Vec<_> = bf_ns
        .iter()
        .map(|&n| common::alloc_out(&b, Elem::F32, 16 * n as usize))
        .collect();
    for &m in &[1u32, 8] {
        let xs = xr.slice(0, u64::from(m * H));
        let t_5_1 = time_us(&b, 8, |batch, _| {
            let os: Vec<_> = bf_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| bf_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps5: Vec<_> = (0..5)
                .map(|i| Bf16Proj {
                    lin: &bf_lins[i],
                    x: &xs,
                    out: &os[i],
                })
                .collect();
            kr.bf16_project_multi(batch, &ps5, m).unwrap();
            kr.bf16_project(batch, &bf_lins[5], &xs, m, &os[5]).unwrap();
        });
        let t_6 = time_us(&b, 8, |batch, _| {
            let os: Vec<_> = bf_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| bf_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps6: Vec<_> = (0..6)
                .map(|i| Bf16Proj {
                    lin: &bf_lins[i],
                    x: &xs,
                    out: &os[i],
                })
                .collect();
            kr.bf16_project_multi(batch, &ps6, m).unwrap();
        });
        println!(
            "[bf16_6way N1-B] M={m}: 5+1={t_5_1:.1} us | 6-way={t_6:.1} us ({:.2}x)",
            t_5_1 / t_6
        );
    }

    // 4. N1-A NVFP4/MXFP8 prefill timing check + T4 MoE prefill (M=512, topk=8)
    let m_pre = 512u32;
    let nslots = m_pre * TOPK;
    let ids: Vec<u32> = (0..nslots).map(|i| (i * 7) % E).collect();
    let (sids, ord) = sort_slots(&ids);
    let sids_v = common::upload_u32(&b, &sids);
    let ord_v = common::upload_bytes(
        &b,
        Elem::I32,
        &ord.iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let x_pre = common::alloc_out(&b, Elem::F16, nslots as usize * H as usize);
    let mid_out = common::alloc_out(&b, Elem::F16, nslots as usize * I as usize);
    let dn_pre_out = common::alloc_out(&b, Elem::F32, nslots as usize * H as usize);
    let x_dn_pre = common::alloc_out(&b, Elem::F16, nslots as usize * I as usize);
    let nv_gu = NativeHost::upload(&rand_native(&mut rng, NativeFmt::NvFp4, E, 2 * I, H), &b);
    let mx_dn = NativeHost::upload(&rand_native(&mut rng, NativeFmt::MxFp8, E, H, I), &b);
    let mut b0 = b.begin();
    let tiles_nv = kr
        .n0_tile_plan(
            &mut b0,
            &sids_v,
            &ord_v,
            nslots,
            E,
            NATIVE_PREFILL_64X64_CFG.tm,
        )
        .unwrap();
    b.wait(b.commit(b0)).unwrap();
    let flops_gu = 2.0 * f64::from(nslots) * f64::from(2 * I) * f64::from(H);
    let flops_dn = 2.0 * f64::from(nslots) * f64::from(H) * f64::from(I);
    let t_nv_gu = time_us(&b, 4, |batch, _| {
        kr.n0_expert_prefill_gumid(
            batch,
            &nv_gu,
            &x_pre,
            &tiles_nv,
            nslots,
            1,
            1,
            20.0,
            20.0,
            NATIVE_PREFILL_64X64_CFG,
            &mid_out,
        )
        .unwrap();
    });
    let t_mx_dn = time_us(&b, 4, |batch, _| {
        kr.n0_expert_prefill(
            batch,
            &mx_dn,
            &x_dn_pre,
            &tiles_nv,
            nslots,
            NATIVE_PREFILL_64X64_CFG,
            &dn_pre_out,
        )
        .unwrap();
    });

    // T4 MoE prefill end-to-end (M=512, topk=8 -> 4096 slots) using fused gumid + hfull_rot_f32
    let t4_bank = HrnaxExpertBank {
        experts: E,
        hidden: H,
        inter: I,
        tier: Tier::T4,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: make_dense(&b, &mut rng, Tier::T4, H, E * 2 * I).w,
        gate_up_s: common::upload_bytes(
            &b,
            Elem::F16,
            &[0x00u8, 0x3Cu8].repeat((E * 2 * I) as usize),
        ),
        gate_up_su: t8_head.su.clone(),
        down_w: make_dense(&b, &mut rng, Tier::T4, I, E * H).w,
        down_s: common::upload_bytes(&b, Elem::F16, &[0x00u8, 0x3Cu8].repeat((E * H) as usize)),
        down_su: common::upload_bytes(&b, Elem::F16, &[0x00u8, 0x3Cu8].repeat((E * I) as usize)),
    };
    let w_pre = common::upload_f32(&b, Elem::F32, &vec![0.125; nslots as usize]);
    let x_t4_in = common::alloc_out(&b, Elem::F16, m_pre as usize * H as usize);
    let t4_out = common::alloc_out(&b, Elem::F16, m_pre as usize * H as usize);
    let ids_pre = common::upload_u32(&b, &ids);
    let t_t4_moe = time_us(&b, 4, |batch, _| {
        kr.routed(
            batch,
            &t4_bank,
            &HrnaxRouted {
                x: &x_t4_in,
                rows: m_pre,
                ids: &ids_pre,
                weights: &w_pre,
                topk: TOPK,
                gate_cap: 20.0,
                up_cap: 20.0,
                out: &t4_out,
            },
            Phase::Prefill,
        )
        .unwrap();
    });
    let _ = (
        NATIVE_PREFILL_CFG,
        N0PrefillCfg {
            ..NATIVE_PREFILL_64X64_CFG
        },
        choose_prefill_nax_tile,
    );
    println!(
        "[n1_a] nvfp4_gumid M=512: {t_nv_gu:.1} us ({:.2} TF) | mxfp8_down M=512: {t_mx_dn:.1} us ({:.2} TF)",
        flops_gu / (t_nv_gu * 1e-6) / 1e12,
        flops_dn / (t_mx_dn * 1e-6) / 1e12,
    );
    println!(
        "[t4_moe_prefill M=512]: {t_t4_moe:.1} us; bench_speed built in {:.1}s",
        t0.elapsed().as_secs_f64()
    );
}

fn zipf_routing(rng: &mut SplitMix64, rows: u32, topk: u32, experts: u32) -> (Vec<u32>, Vec<f32>) {
    // Realistic Zipf(alpha=1.0) expert routing (distinct topk experts per row).
    let mut cdf = Vec::with_capacity(experts as usize);
    let mut sum = 0.0f64;
    for e in 0..experts {
        sum += 1.0 / f64::from(e + 1);
        cdf.push(sum);
    }
    for v in &mut cdf {
        *v /= sum;
    }
    let mut ids = Vec::with_capacity((rows * topk) as usize);
    let mut wts = Vec::with_capacity((rows * topk) as usize);
    for _ in 0..rows {
        let mut chosen = Vec::with_capacity(topk as usize);
        while chosen.len() < topk as usize {
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let mut e = cdf.partition_point(|&c| c < u) as u32;
            if e >= experts {
                e = experts - 1;
            }
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend(chosen);
        wts.extend(std::iter::repeat_n(1.0f32 / topk as f32, topk as usize));
    }
    (ids, wts)
}

#[test]
#[ignore = "synthetic Inkling 2 Mini M5 Max M=1..64 hybrid SIMD/NAX microbench; run with --release -- --ignored --nocapture"]
fn bench_hybrid_m32_m64() {
    use hrnax_kernels::HwClass;
    use hrnax_kernels::NativeExpertBank;
    if cfg!(debug_assertions) {
        println!("refused: run with --release");
        return;
    }
    let b = common::backend();
    let kr_nax = common::kernels(&b, Some(HwClass::Nax));
    let kr_simd = common::kernels(&b, Some(HwClass::Simd));
    let mut rng = SplitMix64::new(0x4859_4252_4944_3634);

    // 1. Dense T4 5-way attn + o_proj + T8/Zipf head + BF16 6-way (F16 & F32) across M = 1, 8, 16, 32, 48, 64.
    let attn_ns = [3072u32, 1024, 1024, 384, 3072];
    let t4_lins: Vec<_> = attn_ns
        .iter()
        .map(|&n| make_dense(&b, &mut rng, Tier::T4, H, n))
        .collect();
    let t4_o = make_dense(&b, &mut rng, Tier::T4, 3072, H);
    let t4_outs: Vec<_> = attn_ns
        .iter()
        .map(|&n| common::alloc_out(&b, Elem::F32, 64 * n as usize))
        .collect();
    let t4_o_out = common::alloc_out(&b, Elem::F32, 64 * H as usize);

    let mut bf_ns = attn_ns.to_vec();
    bf_ns.push(24);
    let bf_lins: Vec<_> = bf_ns
        .iter()
        .map(|&n| Bf16DenseLinear {
            w: common::upload_bytes(&b, Elem::U8, &vec![0u8; n as usize * H as usize * 2]),
            in_features: H,
            out_features: n,
        })
        .collect();
    let bf_outs: Vec<_> = bf_ns
        .iter()
        .map(|&n| common::alloc_out(&b, Elem::F32, 64 * n as usize))
        .collect();

    let t8_head = make_dense(&b, &mut rng, Tier::T8, H, V);
    let perm: Vec<u32> = (0..V).collect();
    let zipf = HrnaxZipfHead {
        w_t8: make_dense(&b, &mut rng, Tier::T8, H, N8).w,
        s_t8: make_dense(&b, &mut rng, Tier::T8, H, N8).s,
        w_t4: make_dense(&b, &mut rng, Tier::T4, H, V - N8).w,
        s_t4: make_dense(&b, &mut rng, Tier::T4, H, V - N8).s,
        su: t8_head.su.clone(),
        vocab_perm: common::upload_u32(&b, &perm),
        in_features: H,
        vocab_size: V,
        t8_rows: N8,
        t4_rows: V - N8,
        tail_codec: hrnax_format::BaseExpertCodec::T4,
    };
    let xr64 = common::upload_bytes(&b, Elem::F16, &vec![0u8; 64 * H as usize * 2]);
    let xr64_o = common::upload_bytes(&b, Elem::F16, &vec![0u8; 64 * 3072 * 2]);
    let cr64 = common::upload_f32(&b, Elem::F32, &[0.0; 64]);
    let x_f32 = common::upload_f32(&b, Elem::F32, &vec![0.1; 64 * H as usize]);
    let out_logits = common::alloc_out(&b, Elem::F32, 64 * V as usize);

    println!("=== Dense & Head: SIMD vs NAX (us) ===");
    for &m in &[1u32, 8, 16, 32, 48, 64] {
        let xs = xr64.slice(0, u64::from(m * H));
        let xs_o = xr64_o.slice(0, u64::from(m * 3072));
        let cs = cr64.slice(0, u64::from(m));
        let rot = RotatedInput { x_rot: &xs, c: &cs };
        let rot_o = RotatedInput {
            x_rot: &xs_o,
            c: &cs,
        };
        let t4_simd = time_us(&b, 4, |batch, _| {
            let os: Vec<_> = t4_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| t4_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps: Vec<_> = t4_lins
                .iter()
                .zip(os.iter())
                .map(|(lin, o)| WaveProj { lin, rot, out: o })
                .collect();
            kr_simd
                .project_wave_prerotated(batch, &ps, m, Phase::Decode)
                .unwrap();
            let oo = t4_o_out.slice(0, u64::from(m * H));
            kr_simd
                .project_prerotated(batch, &t4_o, rot_o, m, Phase::Decode, &oo)
                .unwrap();
        });
        let t4_nax = time_us(&b, 4, |batch, _| {
            let os: Vec<_> = t4_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| t4_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps: Vec<_> = t4_lins
                .iter()
                .zip(os.iter())
                .map(|(lin, o)| WaveProj { lin, rot, out: o })
                .collect();
            kr_nax
                .project_wave_prerotated(batch, &ps, m, Phase::Decode)
                .unwrap();
            let oo = t4_o_out.slice(0, u64::from(m * H));
            kr_nax
                .project_prerotated(batch, &t4_o, rot_o, m, Phase::Decode, &oo)
                .unwrap();
        });

        let x32m = x_f32.slice(0, u64::from(m * H));
        let bf_simd = time_us(&b, 4, |batch, _| {
            let os: Vec<_> = bf_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| bf_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps: Vec<_> = bf_lins
                .iter()
                .zip(os.iter())
                .map(|(lin, o)| Bf16Proj {
                    lin,
                    x: &x32m,
                    out: o,
                })
                .collect();
            kr_simd.bf16_project_multi(batch, &ps, m).unwrap();
        });
        let bf_nax = time_us(&b, 4, |batch, _| {
            let os: Vec<_> = bf_lins
                .iter()
                .enumerate()
                .map(|(i, lin)| bf_outs[i].slice(0, u64::from(m * lin.out_features)))
                .collect();
            let ps: Vec<_> = bf_lins
                .iter()
                .zip(os.iter())
                .map(|(lin, o)| Bf16Proj {
                    lin,
                    x: &x32m,
                    out: o,
                })
                .collect();
            kr_nax.bf16_project_multi(batch, &ps, m).unwrap();
        });

        let outs = out_logits.slice(0, u64::from(m * V));
        let t8_simd = time_us(&b, 4, |batch, _| {
            kr_simd
                .project_prerotated_softcap(batch, &t8_head, rot, m, V, 30.0, &outs)
                .unwrap();
        });
        let t8_nax = time_us(&b, 4, |batch, _| {
            kr_nax
                .project_prerotated_softcap(batch, &t8_head, rot, m, V, 30.0, &outs)
                .unwrap();
        });
        let z_simd = time_us(&b, 4, |batch, _| {
            kr_simd
                .project_zipf_head_prerotated(batch, &zipf, rot, m, Phase::Decode, V, 30.0, &outs)
                .unwrap();
        });
        let z_nax = time_us(&b, 4, |batch, _| {
            kr_nax
                .project_zipf_head_prerotated(batch, &zipf, rot, m, Phase::Decode, V, 30.0, &outs)
                .unwrap();
        });
        println!(
            "M={m:2}: T4(5+o) simd={t4_simd:6.1} dispatch={t4_nax:6.1} | BF16(6w f32) simd={bf_simd:6.1} dispatch={bf_nax:6.1} | T8Head simd={t8_simd:6.1} dispatch={t8_nax:6.1} | ZipfHead simd={z_simd:6.1} dispatch={z_nax:6.1}"
        );
    }

    // 2. Routed MoE (Zipf, E=128, topk=8, D=2304, I=1152) at M = 32, 48, 64.
    let t4_bank = HrnaxExpertBank {
        experts: E,
        hidden: H,
        inter: I,
        tier: Tier::T4,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: make_dense(&b, &mut rng, Tier::T4, H, E * 2 * I).w,
        gate_up_s: common::upload_bytes(
            &b,
            Elem::F16,
            &[0x00u8, 0x3Cu8].repeat((E * 2 * I) as usize),
        ),
        gate_up_su: t8_head.su.clone(),
        down_w: make_dense(&b, &mut rng, Tier::T4, I, E * H).w,
        down_s: common::upload_bytes(&b, Elem::F16, &[0x00u8, 0x3Cu8].repeat((E * H) as usize)),
        down_su: common::upload_bytes(&b, Elem::F16, &[0x00u8, 0x3Cu8].repeat((E * I) as usize)),
    };
    let nv_gu = NativeHost::upload(&rand_native(&mut rng, NativeFmt::NvFp4, E, 2 * I, H), &b);
    let nv_dn = NativeHost::upload(&rand_native(&mut rng, NativeFmt::NvFp4, E, H, I), &b);
    let nv_bank = NativeExpertBank {
        experts: E,
        hidden: H,
        inter: I,
        gate_up: nv_gu,
        down: nv_dn,
        gate_up_tile: Elem::F16,
        down_tile: Elem::F16,
    };
    let mx_gu = NativeHost::upload(&rand_native(&mut rng, NativeFmt::MxFp8, E, 2 * I, H), &b);
    let mx_dn = NativeHost::upload(&rand_native(&mut rng, NativeFmt::MxFp8, E, H, I), &b);
    let mx_bank = NativeExpertBank {
        experts: E,
        hidden: H,
        inter: I,
        gate_up: mx_gu,
        down: mx_dn,
        gate_up_tile: Elem::F16,
        down_tile: Elem::F16,
    };

    let moe_out = common::alloc_out(&b, Elem::F32, 64 * H as usize);
    println!("=== Routed MoE (Zipf, E=128, topk=8, D=2304, I=1152) at M=32, 48, 64 (us) ===");
    for &m in &[32u32, 48, 64] {
        let nslots = m * TOPK;
        let (ids, wts) = zipf_routing(&mut rng, m, TOPK, E);
        let mut counts = vec![0u32; E as usize];
        for &id in &ids {
            counts[id as usize] += 1;
        }
        let max_cnt = *counts.iter().max().unwrap();
        let active_exp = counts.iter().filter(|&&c| c > 0).count();
        let ge16 = counts.iter().filter(|&&c| c >= 16).count();
        let ge16_slots: u32 = counts.iter().filter(|&&c| c >= 16).sum();
        let (sids, ord) = sort_slots(&ids);

        let ids_v = common::upload_u32(&b, &ids);
        let wts_v = common::upload_f32(&b, Elem::F32, &wts);
        let sids_v = common::upload_u32(&b, &sids);
        let ord_v = common::upload_bytes(
            &b,
            Elem::I32,
            &ord.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        let xs = xr64.slice(0, u64::from(m * H));
        let cs = cr64.slice(0, u64::from(m));
        let rot = RotatedInput { x_rot: &xs, c: &cs };
        let x32m = x_f32.slice(0, u64::from(m * H));
        let outm = moe_out.slice(0, u64::from(m * H));

        // T4 R_CAP=8 SIMD bucketed vs T4 Sorted NAX
        let t4_simd = time_us(&b, 4, |batch, _| {
            kr_nax
                .routed_prerotated(
                    batch,
                    &t4_bank,
                    rot,
                    m,
                    &ids_v,
                    &wts_v,
                    TOPK,
                    4.0,
                    25.0,
                    Phase::Decode,
                    &outm,
                )
                .unwrap();
        });
        let t4_nax = time_us(&b, 4, |batch, _| {
            kr_nax
                .routed_prefill_sorted_prerotated(
                    batch, &t4_bank, rot, m, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v, &outm,
                )
                .unwrap();
        });
        let t4_hyb12 = time_us(&b, 4, |batch, _| {
            kr_nax
                .routed_decode_hybrid_prerotated(
                    batch, &t4_bank, rot, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, 12, &outm,
                )
                .unwrap();
        });
        let t4_hyb16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .routed_decode_hybrid_prerotated(
                    batch, &t4_bank, rot, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, 16, &outm,
                )
                .unwrap();
        });

        // NVFP4 (F32 & F16): R_CAP=8 SIMD vs Sorted NAX (default TM=64 vs TM=16/32)
        let nv_simd_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_routed_decode(
                    batch, &nv_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &outm,
                )
                .unwrap();
        });
        let nv_nax64_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted(
                    batch, &nv_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    &outm,
                )
                .unwrap();
        });
        let nv_simd_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_routed_decode(
                    batch, &nv_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &outm,
                )
                .unwrap();
        });
        let nv_nax64_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted(
                    batch, &nv_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    &outm,
                )
                .unwrap();
        });

        // Also time NVFP4 Sorted NAX with small-tile TM=16 and TM=32
        let cfg16 = N0PrefillCfg {
            tm: 16,
            tn: 64,
            tk: 64,
            nsg: 2,
            db: false,
            seg: 32,
            tiny: false,
        };
        let cfg16_dn = N0PrefillCfg {
            tm: 16,
            tn: 32,
            tk: 64,
            nsg: 2,
            db: true,
            seg: 32,
            tiny: false,
        };
        let cfg32 = N0PrefillCfg {
            tm: 32,
            tn: 64,
            tk: 64,
            nsg: 2,
            db: false,
            seg: 32,
            tiny: false,
        };
        let cfg32_dn = N0PrefillCfg {
            tm: 32,
            tn: 32,
            tk: 64,
            nsg: 2,
            db: true,
            seg: 32,
            tiny: false,
        };
        let nv_nax16_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted_with_cfg(
                    batch, &nv_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    cfg16, cfg16_dn, &outm,
                )
                .unwrap();
        });
        let nv_nax32_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted_with_cfg(
                    batch, &nv_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    cfg32, cfg32_dn, &outm,
                )
                .unwrap();
        });
        let nv_nax16_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted_with_cfg(
                    batch, &nv_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    cfg16, cfg16_dn, &outm,
                )
                .unwrap();
        });
        let nv_hyb16_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_decode_hybrid(
                    batch, &nv_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, 16, &outm,
                )
                .unwrap();
        });
        let nv_hyb16_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_decode_hybrid(
                    batch, &nv_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, 16, &outm,
                )
                .unwrap();
        });

        // MXFP8 (F32 & F16): R_CAP=8 SIMD vs Sorted NAX (TM=64 & TM=16)
        let mx_simd_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_routed_decode(
                    batch, &mx_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &outm,
                )
                .unwrap();
        });
        let mx_nax_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted(
                    batch, &mx_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    &outm,
                )
                .unwrap();
        });
        let mx_nax16_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted_with_cfg(
                    batch, &mx_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    cfg16, cfg16, &outm,
                )
                .unwrap();
        });
        let mx_simd_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_routed_decode(
                    batch, &mx_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &outm,
                )
                .unwrap();
        });
        let mx_nax_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_prefill_sorted(
                    batch, &mx_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, &sids_v, &ord_v,
                    &outm,
                )
                .unwrap();
        });
        let mx_hyb16_f32 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_decode_hybrid(
                    batch, &mx_bank, &x32m, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, 16, &outm,
                )
                .unwrap();
        });
        let mx_hyb16_f16 = time_us(&b, 4, |batch, _| {
            kr_nax
                .native_decode_hybrid(
                    batch, &mx_bank, &xs, m, &ids_v, &wts_v, TOPK, 4.0, 25.0, 16, &outm,
                )
                .unwrap();
        });

        println!(
            "M={m} (nslots={nslots}, active_exp={active_exp}/{E}, max_cnt={max_cnt}, cnt>=16: {ge16} exp / {ge16_slots} slots):"
        );
        println!(
            "  T4    : R_CAP=8_SIMD={t4_simd:7.1} us | Sorted_NAX={t4_nax:7.1} us | Hyb12={t4_hyb12:7.1} | Hyb16={t4_hyb16:7.1}"
        );
        println!(
            "  NVFP4 : F32 R_CAP=8={nv_simd_f32:7.1} | NAX32={nv_nax32_f32:7.1} | NAX16={nv_nax16_f32:7.1} | Hyb16={nv_hyb16_f32:7.1} || F16 R_CAP=8={nv_simd_f16:7.1} | NAX16={nv_nax16_f16:7.1} | Hyb16={nv_hyb16_f16:7.1}"
        );
        let _ = (nv_nax64_f32, nv_nax64_f16);
        println!(
            "  MXFP8 : F32 R_CAP=8={mx_simd_f32:7.1} | NAX16={mx_nax16_f32:7.1} | Hyb16={mx_hyb16_f32:7.1} || F16 R_CAP=8={mx_simd_f16:7.1} | NAX64={mx_nax_f16:7.1} | Hyb16={mx_hyb16_f16:7.1}"
        );
        let _ = mx_nax_f32;
    }
}
