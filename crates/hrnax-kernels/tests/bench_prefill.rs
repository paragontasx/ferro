//! Synthetic M5 Max silicon microbenchmark for Inkling 2 Mini HR-NAX MoE prefill (`T4` & `T8`).
//! Uses synthetic random tensors only (zero real model weights).
//!
//! Sweeps `M ∈ {64, 128, 256, 512, 1024, 2048}` (`E = 128`, `topk = 8`, `H = 2304`, `inter = 1152`)
//! under BOTH Uniform and Skewed (Zipf-like) routing, reporting standalone `gate_up`, standalone `down`,
//! per-stage breakdown, and full `routed_prefill_sorted_prerotated` chain (`gpu_us`, `wall_us`, `TFLOPs`).
//!
//! Run with:
//! `cargo test -p hrnax-kernels --release --test bench_prefill -- --ignored --nocapture`

mod common;

use std::time::Instant;

use gpu_rt::{Arg, Backend, Elem, Launch, MetalBackend, TemplateValue, View};
use hrnax_format::Tier;
use hrnax_kernels::defs;
use hrnax_kernels::routed::choose_prefill_nax_tile;
use hrnax_kernels::{HrnaxDenseLinear, HrnaxExpertBank, Phase, RotatedInput, sort_slots};
use hrnax_ref::SplitMix64;

const EXPERTS: u32 = 128;
const TOPK: u32 = 8;
const HIDDEN: u32 = 2304;
const INTER: u32 = 1152;
const MS: [u32; 6] = [64, 128, 256, 512, 1024, 2048];

const WARMUP: usize = 3;
const ITERS: usize = 15;

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    }
}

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
    (median(gpu), median(wall))
}

fn make_fast_dense(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    k: u32,
    n: u32,
) -> HrnaxDenseLinear<MetalBackend> {
    let w_len = n as usize * tier.row_bytes(k) as usize;
    let mut w_bytes = vec![0u8; w_len];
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
) -> HrnaxExpertBank<MetalBackend> {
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
    let bank = HrnaxExpertBank {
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

/// Uniform routing: every expert gets `floor(nslots/E)` or `ceil(nslots/E)` slots, distinct per row.
fn make_uniform_routing(rows: u32, experts: u32, topk: u32) -> (Vec<u32>, Vec<f32>) {
    let nslots = (rows * topk) as usize;
    let mut ids = Vec::with_capacity(nslots);
    let mut wts = Vec::with_capacity(nslots);
    for i in 0..nslots {
        ids.push((i as u32) % experts);
        wts.push(1.0 / topk as f32);
    }
    (ids, wts)
}

/// Realistic Zipf-like skewed routing (`p(e) ~ 1 / (rank + 4)^0.95`, shuffled expert ranks,
/// distinct experts per token row): top experts get ~4-6x mean load while cold experts get ~0.2x.
fn make_zipf_routing(
    rng: &mut SplitMix64,
    rows: u32,
    experts: u32,
    topk: u32,
) -> (Vec<u32>, Vec<f32>) {
    let e = experts as usize;
    let mut perm: Vec<u32> = (0..experts).collect();
    for i in (1..e).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut cdf = Vec::with_capacity(e);
    let mut acc = 0.0f64;
    for r in 0..e {
        acc += 1.0 / ((r as f64) + 4.0).powf(0.95);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }
    let sample_rank = |rng: &mut SplitMix64| -> u32 {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let idx = cdf.partition_point(|&c| c < u).min(e - 1);
        perm[idx]
    };

    let nslots = (rows * topk) as usize;
    let mut ids = Vec::with_capacity(nslots);
    let mut wts = Vec::with_capacity(nslots);
    let mut row_seen = vec![false; e];
    let mut chosen = Vec::with_capacity(topk as usize);
    for _ in 0..rows {
        chosen.clear();
        while chosen.len() < topk as usize {
            let mut ex = sample_rank(rng);
            while row_seen[ex as usize] {
                ex = (ex + 1) % experts;
            }
            row_seen[ex as usize] = true;
            chosen.push(ex);
        }
        for &ex in &chosen {
            row_seen[ex as usize] = false;
            ids.push(ex);
            wts.push(1.0 / topk as f32);
        }
    }
    (ids, wts)
}

fn route_summary(ids: &[u32], experts: u32) -> (u32, u32, u32, u32) {
    let mut cnt = vec![0u32; experts as usize];
    for &e in ids {
        cnt[e as usize] += 1;
    }
    let active = cnt.iter().filter(|&&c| c > 0).count() as u32;
    cnt.sort_unstable();
    let p50 = cnt[cnt.len() / 2];
    let p90 = cnt[(cnt.len() * 9) / 10];
    let max = *cnt.last().unwrap_or(&0);
    (active, p50, p90, max)
}

/// Time a single MoE NAX projection directly via `defs::t4/t8_moe_prefill_nax` using the
/// production tile table built by `defs::moe_tile_plan` for `(tm, tn, nsg)`.
#[allow(clippy::too_many_arguments)]
fn time_moe_proj_direct(
    b: &MetalBackend,
    tier: Tier,
    x_sorted: &View<MetalBackend>,
    c_sorted: &View<MetalBackend>,
    w: &View<MetalBackend>,
    s: &View<MetalBackend>,
    sids: &View<MetalBackend>,
    ord: &View<MetalBackend>,
    nslots: u32,
    experts: u32,
    k_dim: u32,
    n_dim: u32,
    tm: u32,
    tn: u32,
    nsg: u32,
    out_elem: Elem,
    reps: usize,
) -> (f64, f64) {
    let max_tiles = nslots.min(nslots.div_ceil(tm) + experts);
    let tile_exp = common::alloc_out(b, Elem::U32, max_tiles as usize);
    let tile_off = common::alloc_out(b, Elem::U32, max_tiles as usize);
    let tile_len = common::alloc_out(b, Elem::U32, max_tiles as usize);
    let inv_ord = common::alloc_out(b, Elem::U32, nslots as usize);
    let out_sorted = common::alloc_out(b, out_elem, nslots as usize * n_dim as usize);

    let plan_def = defs::moe_tile_plan();
    let plan_pipe = b
        .pipeline(
            &plan_def,
            &gpu_rt::Instance {
                templates: &[("TM", TemplateValue::Int(tm as i32))],
                inputs: &[
                    (Elem::U32, false),
                    (Elem::I32, false),
                    (Elem::U32, true),
                    (Elem::U32, true),
                    (Elem::U32, true),
                ],
                outputs: &[Elem::U32, Elem::U32, Elem::U32, Elem::U32],
            },
        )
        .unwrap();
    {
        let mut batch = b.begin();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &plan_pipe,
                inputs: &[
                    Arg::Buf(sids),
                    Arg::Buf(ord),
                    Arg::scalar_u32(nslots),
                    Arg::scalar_u32(experts),
                    Arg::scalar_u32(max_tiles),
                ],
                outputs: &[&tile_exp, &tile_off, &tile_len, &inv_ord],
                grid: [256, 1, 1],
                group: [256, 1, 1],
            },
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
    }

    let (proj_def, proj_templates, proj_out) = match tier {
        Tier::T4 => (
            defs::t4_moe_prefill_nax(),
            vec![
                ("TM", TemplateValue::Int(tm as i32)),
                ("TN", TemplateValue::Int(tn as i32)),
                ("NSG", TemplateValue::Int(nsg as i32)),
                ("OutT", TemplateValue::Type(out_elem)),
            ],
            out_elem,
        ),
        Tier::T8 => {
            assert_eq!(out_elem, Elem::F32);
            (
                defs::t8_moe_prefill_nax(),
                vec![
                    ("TM", TemplateValue::Int(tm as i32)),
                    ("TN", TemplateValue::Int(tn as i32)),
                    ("NSG", TemplateValue::Int(nsg as i32)),
                ],
                Elem::F32,
            )
        }
    };
    let proj_pipe = b
        .pipeline(
            &proj_def,
            &gpu_rt::Instance {
                templates: &proj_templates,
                inputs: &[
                    (Elem::F16, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::U32, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                outputs: &[proj_out],
            },
        )
        .unwrap();
    let tg = nsg * 32;
    let n_tiles = n_dim.div_ceil(tn);
    time_batched_us(b, reps, |batch, _| {
        b.dispatch(
            batch,
            &Launch {
                pipeline: &proj_pipe,
                inputs: &[
                    Arg::Buf(x_sorted),
                    Arg::Buf(c_sorted),
                    Arg::Buf(w),
                    Arg::Buf(s),
                    Arg::Buf(&tile_exp),
                    Arg::Buf(&tile_off),
                    Arg::Buf(&tile_len),
                    Arg::scalar_i32(n_dim as i32),
                    Arg::scalar_i32(k_dim as i32),
                ],
                outputs: &[&out_sorted],
                grid: [max_tiles * tg, n_tiles, 1],
                group: [tg, 1, 1],
            },
        )
        .unwrap();
    })
}

#[test]
#[ignore = "synthetic M5 Max MoE prefill sweep; run with --release -- --ignored --nocapture"]
fn bench_moe_prefill_sweep_m5_max() {
    let b = common::backend();
    let runner = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x50EF_1111);

    println!(
        "\n=== HR-NAX MoE Prefill Sweep (device={}, hw={:?}, E={EXPERTS}, topk={TOPK}, H={HIDDEN}, I={INTER}, {}w/{}i median) ===",
        b.caps().device_name,
        runner.hw_class(),
        WARMUP,
        ITERS,
    );

    // 0. Dense reference ceiling at M=2048 (2304->3072, T4 & T8)
    println!("\n--- 0. Dense NAX Reference Ceiling (2304->3072, M=2048, OutT=F32) ---");
    {
        let (x_rot, c, _) = common::make_rotated_input_f16(&b, &mut rng, 2048, HIDDEN);
        let y = common::alloc_out(&b, Elem::F32, 2048 * 3072);
        let flops = 2.0 * 2048.0 * f64::from(HIDDEN) * 3072.0;
        for &tier in &[Tier::T4, Tier::T8] {
            let lin = make_fast_dense(&b, &mut rng, tier, HIDDEN, 3072);
            let (gpu, wall) = time_batched_us(&b, 4, |batch, _| {
                runner
                    .project_prerotated(
                        batch,
                        &lin,
                        RotatedInput {
                            x_rot: &x_rot,
                            c: &c,
                        },
                        2048,
                        Phase::Prefill,
                        &y,
                    )
                    .unwrap();
            });
            let tf = flops / (gpu * 1e-6) / 1e12;
            println!(
                "  dense_{tier:<2} 2304->3072 M=2048: gpu={gpu:7.1} us  wall={wall:7.1} us  {tf:6.2} TFLOPs"
            );
        }
    }

    // Shared input buffers up to M=2048
    let (x_rot_all, c_all, _) = common::make_rotated_input_f16(&b, &mut rng, 2048, HIDDEN);
    let max_slots = (2048 * TOPK) as usize;
    let x_sorted_gu = common::alloc_out(&b, Elem::F16, max_slots * HIDDEN as usize);
    let x_sorted_dn = common::alloc_out(&b, Elem::F16, max_slots * INTER as usize);
    let c_sorted_all = common::alloc_out(&b, Elem::F32, max_slots);
    let out_all = common::alloc_out(&b, Elem::F32, 2048 * HIDDEN as usize);

    {
        let raw_gu = common::rand_normal_f32(&mut rng, max_slots * HIDDEN as usize, 0.7);
        b.write(
            &x_sorted_gu.buf,
            0,
            &gpu_rt::elem::host::encode_f32(Elem::F16, &raw_gu),
        )
        .unwrap();
        let raw_dn = common::rand_normal_f32(&mut rng, max_slots * INTER as usize, 0.7);
        b.write(
            &x_sorted_dn.buf,
            0,
            &gpu_rt::elem::host::encode_f32(Elem::F16, &raw_dn),
        )
        .unwrap();
    }

    for &tier in &[Tier::T4, Tier::T8] {
        println!(
            "\n==================== TIER {tier} (E={EXPERTS}, topk={TOPK}, H={HIDDEN}, I={INTER}) ===================="
        );
        let bank = make_fast_bank(&b, &mut rng, tier, EXPERTS, HIDDEN, INTER);

        for dist in ["uniform", "zipf"] {
            println!(
                "\n--- {tier} Routing={dist} | Full routed_prefill_sorted_prerotated + Standalone gate_up/down ---"
            );
            println!(
                "  {:>4}  {:>6}  {:>8}  {:>15} | {:>18} | {:>18} | {:>24}",
                "M",
                "slots",
                "tile",
                "act/p50/p90/max",
                "gate_up us (TF)",
                "down us (TF)",
                "full_chain gpu/wall (TF)"
            );
            for &m in &MS {
                let nslots = m * TOPK;
                let (ids, wts) = if dist == "uniform" {
                    make_uniform_routing(m, EXPERTS, TOPK)
                } else {
                    make_zipf_routing(&mut rng, m, EXPERTS, TOPK)
                };
                let (act, p50, p90, max) = route_summary(&ids, EXPERTS);
                let (sids_h, ord_h) = sort_slots(&ids);
                let sids_v = common::upload_u32(&b, &sids_h);
                let ord_v = common::upload_i32(&b, &ord_h);
                let wts_v = common::upload_f32(&b, Elem::F32, &wts);

                let xr = x_rot_all.slice(0, u64::from(m) * u64::from(HIDDEN));
                let c = c_all.slice(0, u64::from(m));
                let out = out_all.slice(0, u64::from(m) * u64::from(HIDDEN));
                let xs_gu = x_sorted_gu.slice(0, u64::from(nslots) * u64::from(HIDDEN));
                let xs_dn = x_sorted_dn.slice(0, u64::from(nslots) * u64::from(INTER));
                let cs = c_sorted_all.slice(0, u64::from(nslots));

                let reps = match m {
                    64..=256 => 4,
                    512 => 3,
                    _ => 2,
                };

                let (tm, tn, nsg) = choose_prefill_nax_tile(tier, nslots, EXPERTS);
                let dn_out_elem = if tier == Tier::T4 {
                    Elem::BF16
                } else {
                    Elem::F32
                };
                let (gu_gpu, _gu_wall) = time_moe_proj_direct(
                    &b,
                    tier,
                    &xs_gu,
                    &cs,
                    &bank.gate_up_w,
                    &bank.gate_up_s,
                    &sids_v,
                    &ord_v,
                    nslots,
                    EXPERTS,
                    HIDDEN,
                    2 * INTER,
                    tm,
                    tn,
                    nsg,
                    Elem::F32,
                    reps,
                );
                let (dn_gpu, _dn_wall) = time_moe_proj_direct(
                    &b,
                    tier,
                    &xs_dn,
                    &cs,
                    &bank.down_w,
                    &bank.down_s,
                    &sids_v,
                    &ord_v,
                    nslots,
                    EXPERTS,
                    INTER,
                    HIDDEN,
                    tm,
                    tn,
                    nsg,
                    dn_out_elem,
                    reps,
                );
                let (full_gpu, full_wall) = time_batched_us(&b, reps, |batch, _| {
                    runner
                        .routed_prefill_sorted_prerotated(
                            batch,
                            &bank,
                            RotatedInput { x_rot: &xr, c: &c },
                            m,
                            &wts_v,
                            TOPK,
                            4.0,
                            25.0,
                            &sids_v,
                            &ord_v,
                            &out,
                        )
                        .unwrap();
                });

                let gu_flops = 2.0 * f64::from(nslots) * f64::from(HIDDEN) * f64::from(2 * INTER);
                let dn_flops = 2.0 * f64::from(nslots) * f64::from(INTER) * f64::from(HIDDEN);
                let tot_flops = gu_flops + dn_flops;

                let gu_tf = gu_flops / (gu_gpu * 1e-6) / 1e12;
                let dn_tf = dn_flops / (dn_gpu * 1e-6) / 1e12;
                let full_tf = tot_flops / (full_gpu * 1e-6) / 1e12;
                let tile_str = format!("{tm}x{tn}S{nsg}");
                let rstat = format!("{act:3}/{p50:3}/{p90:3}/{max:3}");
                println!(
                    "  {m:4}  {nslots:6}  {tile_str:>8}  {rstat:>15} | {gu_gpu:8.1} ({gu_tf:5.2} TF) | {dn_gpu:8.1} ({dn_tf:5.2} TF) | {full_gpu:7.1}/{full_wall:7.1} ({full_tf:5.2} TF)",
                );
            }
        }

        // Stage breakdown at M=256 and M=2048 (zipf)
        for &m in &[256u32, 2048] {
            let nslots = m * TOPK;
            let (ids, wts) = make_zipf_routing(&mut rng, m, EXPERTS, TOPK);
            let (sids_h, ord_h) = sort_slots(&ids);
            let sids_v = common::upload_u32(&b, &sids_h);
            let ord_v = common::upload_i32(&b, &ord_h);
            let wts_v = common::upload_f32(&b, Elem::F32, &wts);

            let xr = x_rot_all.slice(0, u64::from(m) * u64::from(HIDDEN));
            let c = c_all.slice(0, u64::from(m));
            let out = out_all.slice(0, u64::from(m) * u64::from(HIDDEN));
            let xs_gu = x_sorted_gu.slice(0, u64::from(nslots) * u64::from(HIDDEN));
            let xs_dn = x_sorted_dn.slice(0, u64::from(nslots) * u64::from(INTER));
            let cs = c_sorted_all.slice(0, u64::from(nslots));
            let gu_out = common::alloc_out(&b, Elem::F32, nslots as usize * (2 * INTER) as usize);
            let dn_out = common::alloc_out(&b, Elem::F32, nslots as usize * HIDDEN as usize);

            let (tm, _, _) = choose_prefill_nax_tile(tier, nslots, EXPERTS);
            let max_tiles = nslots.min(nslots.div_ceil(tm) + EXPERTS);
            let tile_exp = common::alloc_out(&b, Elem::U32, max_tiles as usize);
            let tile_off = common::alloc_out(&b, Elem::U32, max_tiles as usize);
            let tile_len = common::alloc_out(&b, Elem::U32, max_tiles as usize);
            let inv_ord = common::alloc_out(&b, Elem::U32, nslots as usize);

            let plan_pipe = b
                .pipeline(
                    &defs::moe_tile_plan(),
                    &gpu_rt::Instance {
                        templates: &[("TM", TemplateValue::Int(tm as i32))],
                        inputs: &[
                            (Elem::U32, false),
                            (Elem::I32, false),
                            (Elem::U32, true),
                            (Elem::U32, true),
                            (Elem::U32, true),
                        ],
                        outputs: &[Elem::U32, Elem::U32, Elem::U32, Elem::U32],
                    },
                )
                .unwrap();
            let gather_pipe = b
                .pipeline(
                    &defs::moe_gather_rot(),
                    &gpu_rt::Instance {
                        templates: &[],
                        inputs: &[
                            (Elem::F16, false),
                            (Elem::F32, false),
                            (Elem::I32, false),
                            (Elem::U32, true),
                            (Elem::U32, true),
                        ],
                        outputs: &[Elem::F16, Elem::F32],
                    },
                )
                .unwrap();
            let red_pipe = b
                .pipeline(
                    &defs::moe_scatter_reduce(),
                    &gpu_rt::Instance {
                        templates: &[("OutT", TemplateValue::Type(Elem::F32))],
                        inputs: &[
                            (Elem::F32, false),
                            (Elem::U32, false),
                            (Elem::F32, false),
                            (Elem::U32, true),
                            (Elem::U32, true),
                        ],
                        outputs: &[Elem::F32],
                    },
                )
                .unwrap();

            let (t_plan, _) = time_batched_us(&b, 8, |batch, _| {
                b.dispatch(
                    batch,
                    &Launch {
                        pipeline: &plan_pipe,
                        inputs: &[
                            Arg::Buf(&sids_v),
                            Arg::Buf(&ord_v),
                            Arg::scalar_u32(nslots),
                            Arg::scalar_u32(EXPERTS),
                            Arg::scalar_u32(max_tiles),
                        ],
                        outputs: &[&tile_exp, &tile_off, &tile_len, &inv_ord],
                        grid: [256, 1, 1],
                        group: [256, 1, 1],
                    },
                )
                .unwrap();
            });
            let (t_gath, _) = time_batched_us(&b, 8, |batch, _| {
                b.dispatch(
                    batch,
                    &Launch {
                        pipeline: &gather_pipe,
                        inputs: &[
                            Arg::Buf(&xr),
                            Arg::Buf(&c),
                            Arg::Buf(&ord_v),
                            Arg::scalar_u32(HIDDEN),
                            Arg::scalar_u32(TOPK),
                        ],
                        outputs: &[&xs_gu, &cs],
                        grid: [HIDDEN / 8, nslots, 1],
                        group: [(HIDDEN / 8).min(256), 1, 1],
                    },
                )
                .unwrap();
            });
            let (t_mid, _) = time_batched_us(&b, 4, |batch, _| {
                runner
                    .mid_softcap_hfull(
                        batch,
                        &gu_out,
                        &sids_v,
                        &bank.down_su,
                        nslots,
                        INTER,
                        4.0,
                        25.0,
                        &xs_dn,
                        &cs,
                    )
                    .unwrap();
            });
            let (t_red, _) = time_batched_us(&b, 4, |batch, _| {
                b.dispatch(
                    batch,
                    &Launch {
                        pipeline: &red_pipe,
                        inputs: &[
                            Arg::Buf(&dn_out),
                            Arg::Buf(&inv_ord),
                            Arg::Buf(&wts_v),
                            Arg::scalar_u32(HIDDEN),
                            Arg::scalar_u32(TOPK),
                        ],
                        outputs: &[&out],
                        grid: [HIDDEN / 4, m, 1],
                        group: [(HIDDEN / 4).min(256), 1, 1],
                    },
                )
                .unwrap();
            });
            println!(
                "  [{tier} zipf M={m:4} non-GEMM stages] tile_plan={t_plan:5.1} us | gather_rot={t_gath:6.1} us | mid_softcap_hfull={t_mid:6.1} us | scatter_reduce={t_red:6.1} us | sum={:6.1} us",
                t_plan + t_gath + t_mid + t_red
            );
        }

        if tier == Tier::T4 {
            println!(
                "\n--- T4 Down TN=64 vs TN=128 Comparison (BF16 out_sorted, Zipf routing) ---"
            );
            println!(
                "  {:>4}  {:>6}  {:>18} | {:>18} | {:>18}",
                "M", "slots", "TN=64 us (TF)", "TMx128 us (TF)", "32x128S4 us (TF)"
            );
            for &m in &MS {
                let nslots = m * TOPK;
                let (ids, _) = make_zipf_routing(&mut rng, m, EXPERTS, TOPK);
                let (sids_h, ord_h) = sort_slots(&ids);
                let sids_v = common::upload_u32(&b, &sids_h);
                let ord_v = common::upload_i32(&b, &ord_h);
                let xs_dn = x_sorted_dn.slice(0, u64::from(nslots) * u64::from(INTER));
                let cs = c_sorted_all.slice(0, u64::from(nslots));
                let reps = match m {
                    64..=256 => 4,
                    512 => 3,
                    _ => 2,
                };
                let (tm, tn64, nsg64) = choose_prefill_nax_tile(tier, nslots, EXPERTS);
                let dn_nsg128 = match tm {
                    8 => 1,
                    16 => 2,
                    _ => 4,
                };
                let dn_flops = 2.0 * f64::from(nslots) * f64::from(INTER) * f64::from(HIDDEN);
                let (t64, _) = time_moe_proj_direct(
                    &b,
                    tier,
                    &xs_dn,
                    &cs,
                    &bank.down_w,
                    &bank.down_s,
                    &sids_v,
                    &ord_v,
                    nslots,
                    EXPERTS,
                    INTER,
                    HIDDEN,
                    tm,
                    tn64,
                    nsg64,
                    Elem::BF16,
                    reps,
                );
                let (t128, _) = time_moe_proj_direct(
                    &b,
                    tier,
                    &xs_dn,
                    &cs,
                    &bank.down_w,
                    &bank.down_s,
                    &sids_v,
                    &ord_v,
                    nslots,
                    EXPERTS,
                    INTER,
                    HIDDEN,
                    tm,
                    128,
                    dn_nsg128,
                    Elem::BF16,
                    reps,
                );
                let (t32_128, _) = time_moe_proj_direct(
                    &b,
                    tier,
                    &xs_dn,
                    &cs,
                    &bank.down_w,
                    &bank.down_s,
                    &sids_v,
                    &ord_v,
                    nslots,
                    EXPERTS,
                    INTER,
                    HIDDEN,
                    32,
                    128,
                    4,
                    Elem::BF16,
                    reps,
                );
                let tf64 = dn_flops / (t64 * 1e-6) / 1e12;
                let tf128 = dn_flops / (t128 * 1e-6) / 1e12;
                let tf32 = dn_flops / (t32_128 * 1e-6) / 1e12;
                println!(
                    "  {m:4}  {nslots:6}  {t64:8.1} ({tf64:5.2} TF) | {t128:8.1} ({tf128:5.2} TF) | {t32_128:8.1} ({tf32:5.2} TF)",
                );
            }
        }
    }
    println!();
}
