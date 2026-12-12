//! Synthetic 40-layer real-width `Qwen4-35B-A3B` Metal GPU dispatch & latency audit (`Wave Q7-3`).
//!
//! Uses **ZERO real model weights**: builds a rotating SLC-cold synthetic weight bank (`~1.8–2.6 GiB`
//! GPU RAM, `> 14×` M5 Max SLC) at exact 40-layer `Qwen4-35B-A3B` geometry (`H=2048, hc_w=8192,
//! 30L DeltaNet 16K/32V×128 + 10L QSA 16Q/2KV×256 + 4Q/1KV×128 indexer, E=256, top_k=8, I=512,
//! V=248320`).
//!
//! Measures across `HrnaxS1` (`S1-32G`), `HrnaxQ1` (`Q1-128G`), and `Bf16` (with Q7 fusions):
//! 1. Exact Metal `LastBatchTiming` (`gpu_ms`, `encode_ms`, `wall_ms`, `dispatches`, `barriers`)
//!    and per-family launch breakdown at `M=1` decode (`ctx = 128` and `ctx = 4096`).
//! 2. `M=8` DFlash2 verify chain `gpu_ms` / `wall_ms` + strict `0-ULP` row-invariance check
//!    (`M=1 == M=8`) at full 40-layer real geometry!
//! 3. `M=512` and `M=2048` prefill `wall_ms`, throughput (`p-tok/s`), and peak `ScratchPool` MiB!
//!
//! Run on a quiet M5 Max with:
//! `cargo test --release -p model-qwen4 --test decode_audit -- --ignored --nocapture`

#![cfg(target_os = "macos")]

use std::sync::Arc;
use std::time::Instant;

use gpu_rt::{Backend, Elem, MetalBackend, metal};
use hrnax_ref::V6Layout;
use model_qwen4::bench_synth::{
    SyntheticProfile, build_synthetic_40l_qwen4, profile_40l_moe_only_ms, profile_40l_stages,
    seed_synthetic_qsa_ctx,
};
use model_qwen4::{
    GIB, KvDtype, PleMode, Qwen4BillParams, Qwen4Config, compute_bill, hrnax_v6_weight_bytes,
};

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    let m = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[m - 1] + xs[m])
    } else {
        xs[m]
    }
}

fn audit_profile(label: &str, profile: SyntheticProfile) {
    println!("\n======================================================================");
    println!("QWEN4-35B-A3B SYNTHETIC 40L AUDIT — {label} (0 real weights)");
    println!("======================================================================");

    let backend = Arc::new(metal().expect("Metal backend"));
    let t_build = Instant::now();
    let model = build_synthetic_40l_qwen4(
        Arc::clone(&backend),
        profile,
        KvDtype::Q8,
        Elem::BF16,
        4608,
        2048,
    )
    .expect("build synthetic 40L model");
    let res_sets = backend.residency_sets();
    let total_res_gib: f64 =
        res_sets.iter().map(|&(_, b, _)| b as f64).sum::<f64>() / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Built 40L synthetic model in {:.2}s | residency={total_res_gib:.2} GiB | act={:?} kv=Q8",
        t_build.elapsed().as_secs_f64(),
        model.act_dtype(),
    );

    let mut st = model.new_state(4608).expect("new_state(4608)");

    // 1. Warm up pipelines + prefill 128 tokens (dense regime).
    let prompt_128: Vec<u32> = (0..128).map(|i| ((i * 97 + 13) % 248_000) as u32).collect();
    model.prefill(&mut st, &prompt_128).expect("prefill 128");
    for w in 0..5u32 {
        model.decode_step(&mut st, 100 + w).expect("warmup decode");
    }

    // Measure 1 single M=1 decode launch breakdown!
    let _ = model.take_launch_counts();
    model
        .decode_step(&mut st, 777)
        .expect("launch count decode");
    let lt_once = backend.last_batch_timing();
    let (q_l, h_l, o_l) = model.take_launch_counts();
    let q_sum: u64 = q_l.values().sum();
    let h_sum: u64 = h_l.values().sum();
    let o_sum: u64 = o_l.values().sum();
    println!(
        "M=1 DISPATCHES (ctx={}): metal_dispatches={} metal_barriers={} | qwen4={} hrnax={} ops={} (sum={})",
        st.seq_len(),
        lt_once.dispatches,
        lt_once.barriers,
        q_sum,
        h_sum,
        o_sum,
        q_sum + h_sum + o_sum
    );
    println!("  qwen4 kernels: {q_l:?}");
    println!("  hrnax kernels: {h_l:?}");
    println!("  ops kernels:   {o_l:?}");

    // 2. Steady-state M=1 decode latency at ctx ~ 140 (21 steps).
    let mut walls = Vec::with_capacity(21);
    let mut gpus = Vec::with_capacity(21);
    let mut encs = Vec::with_capacity(21);
    for i in 0..21u32 {
        let t0 = Instant::now();
        model.decode_step(&mut st, 200 + i).expect("decode M=1");
        walls.push(t0.elapsed().as_secs_f64() * 1e3);
        let lt = backend.last_batch_timing();
        gpus.push(lt.gpu_seconds * 1e3);
        encs.push(lt.encode_seconds * 1e3);
    }
    let m1_wall = median(walls);
    let m1_gpu = median(gpus);
    let m1_enc = median(encs);
    println!(
        "M=1 DECODE (ctx~150): wall={m1_wall:.2} ms ({:.1} tok/s) | gpu={m1_gpu:.2} ms ({:.1} tok/s) | encode={m1_enc:.2} ms",
        1000.0 / m1_wall,
        1000.0 / m1_gpu,
    );

    // 3. M=8 verify_chain latency + strict 0-ULP check at real 40L geometry!
    let mut st_ref = model.new_state(4608).expect("st_ref");
    let mut st_ver = model.new_state(4608).expect("st_ver");
    model
        .prefill(&mut st_ref, &prompt_128[..32])
        .expect("ref prefill");
    model
        .prefill(&mut st_ver, &prompt_128[..32])
        .expect("ver prefill");
    let chain8 = [42u32, 107, 513, 2049, 8191, 16385, 32769, 65537];
    let ver_out = model
        .verify_chain(&mut st_ver, &chain8, None)
        .expect("verify 8");
    for (j, &tok) in chain8.iter().enumerate() {
        model.decode_step(&mut st_ref, tok).expect("ref decode");
        let r_bits: Vec<u32> = model
            .logits_f32(&st_ref)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let v_bits: Vec<u32> = ver_out
            .logits_row_f32(backend.as_ref(), j as u32)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            v_bits, r_bits,
            "{label}: 40L M=8 verify row {j} must be 0-ULP identical to M=1 decode!"
        );
    }
    println!("40L M=8 vs M=1 ZERO-ULP CHECK: PASS (8/8 rows × 248,320 logits bitwise identical)");

    let mut m8_walls = Vec::with_capacity(9);
    let mut m8_gpus = Vec::with_capacity(9);
    for r in 0..9u32 {
        model.reset_state(&mut st_ver).unwrap();
        model.prefill(&mut st_ver, &prompt_128[..32]).unwrap();
        let c: Vec<u32> = chain8.iter().map(|&x| x + r).collect();
        let t0 = Instant::now();
        let _ = model
            .verify_chain(&mut st_ver, &c, None)
            .expect("m8 verify");
        m8_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        m8_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
    }
    let m8_wall = median(m8_walls);
    let m8_gpu = median(m8_gpus);
    println!(
        "M=8 VERIFY (40L): wall={m8_wall:.2} ms/round | gpu={m8_gpu:.2} ms/round (at 5 tok/rd => {:.1} tok/s)",
        5000.0 / m8_wall,
    );
    drop(st_ref);
    drop(st_ver);

    // 4. Prefill throughput at M=512 (dense QSA) and M=2048 (dense QSA, bounded flush!).
    let prompt_512: Vec<u32> = (0..512)
        .map(|i| ((i * 131 + 17) % 248_000) as u32)
        .collect();
    let prompt_2048: Vec<u32> = (0..2048)
        .map(|i| ((i * 137 + 29) % 248_000) as u32)
        .collect();

    // Warmup M=512
    model.reset_state(&mut st).unwrap();
    model.prefill(&mut st, &prompt_512).expect("warmup 512");
    let mut p512_ms = Vec::with_capacity(3);
    for _ in 0..3 {
        model.reset_state(&mut st).unwrap();
        let t0 = Instant::now();
        model.prefill(&mut st, &prompt_512).expect("prefill 512");
        p512_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let p512 = median(p512_ms);
    println!(
        "PREFILL M=512 (40L):  wall={p512:.1} ms ({:.0} p-tok/s)",
        512_000.0 / p512,
    );

    // Warmup M=2048 + check ScratchPool peak!
    model.reset_state(&mut st).unwrap();
    model.prefill(&mut st, &prompt_2048).expect("warmup 2048");
    let mut p2048_ms = Vec::with_capacity(3);
    for _ in 0..3 {
        model.reset_state(&mut st).unwrap();
        let t0 = Instant::now();
        model.prefill(&mut st, &prompt_2048).expect("prefill 2048");
        p2048_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let p2048 = median(p2048_ms);
    let sc = model.scratch_stats();
    println!(
        "PREFILL M=2048 (40L): wall={p2048:.1} ms ({:.0} p-tok/s) | scratch_alloc={:.1} MiB ({} bufs, {} reused)",
        2_048_000.0 / p2048,
        sc.allocated_bytes as f64 / (1024.0 * 1024.0),
        sc.allocated,
        sc.reused,
    );

    // 5. Sparse regime M=1 decode at ctx = 4096 (QSA sparse indexer active, budget = 2048!).
    model
        .prefill(&mut st, &prompt_2048)
        .expect("prefill to 4096");
    let mut sp_walls = Vec::with_capacity(15);
    let mut sp_gpus = Vec::with_capacity(15);
    for i in 0..15u32 {
        let t0 = Instant::now();
        model.decode_step(&mut st, 900 + i).expect("sparse decode");
        sp_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        sp_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
    }
    let sp_wall = median(sp_walls);
    let sp_gpu = median(sp_gpus);
    let lt_sp = backend.last_batch_timing();
    println!(
        "M=1 SPARSE DECODE (ctx={}): wall={sp_wall:.2} ms ({:.1} tok/s) | gpu={sp_gpu:.2} ms ({:.1} tok/s) | dispatches={} barriers={}",
        st.seq_len(),
        1000.0 / sp_wall,
        1000.0 / sp_gpu,
        lt_sp.dispatches,
        lt_sp.barriers,
    );
}

#[test]
#[ignore = "synthetic 40-layer M5 Max silicon timing audit (run explicitly on quiet machine with --release --ignored --nocapture)"]
fn synthetic_40l_qwen4_decode_and_prefill_audit() {
    audit_profile("HRNAX-S1 (32G Profile)", SyntheticProfile::HrnaxS1);
    audit_profile("HRNAX-Q1 (T8 DN Profile)", SyntheticProfile::HrnaxQ1);
    audit_profile(
        "HRNAX-Q1-Final (BF16 DN Shipped)",
        SyntheticProfile::HrnaxQ1Final,
    );
    audit_profile("BF16 + Q7 Fusions", SyntheticProfile::Bf16);
}

#[test]
#[ignore = "per-subsystem Metal GPU stage profiler across M=1, M=8, M=2048 (0 real weights)"]
fn synthetic_40l_stage_profile() {
    for (label, profile) in [
        (
            "HRNAX-Q1-Final (BF16 DN Shipped)",
            SyntheticProfile::HrnaxQ1Final,
        ),
        (
            "HRNAX-Q1-DL1 (dl1_4.5b + BF16 Trunk)",
            SyntheticProfile::HrnaxQ1Dl1,
        ),
        ("HRNAX-S1 (32G Profile)", SyntheticProfile::HrnaxS1),
    ] {
        let backend = Arc::new(metal().expect("Metal backend"));
        let model = build_synthetic_40l_qwen4(
            Arc::clone(&backend),
            profile,
            KvDtype::Q8,
            Elem::BF16,
            4608,
            2048,
        )
        .expect("build synthetic 40L model");
        profile_40l_stages(&model, label).expect("stage profile");
    }
}

#[test]
#[ignore = "Tier-1 prefill wave 40L M5 Max matrix: Q1-Final, Q1-DL1, S1 across M=2048/4096/8192, ctx=2K/8K/32K/128K, and M=1/M=8 0-ULP (0 real weights)"]
fn synthetic_40l_prefill_t1_matrix() {
    let profiles = [
        (
            "Q1-Final (BF16 DN+QSA, T6 MoE)",
            SyntheticProfile::HrnaxQ1Final,
        ),
        (
            "Q1-DL1 (BF16 DN+QSA, dl1_4.5b)",
            SyntheticProfile::HrnaxQ1Dl1,
        ),
        ("S1 (T8 DN+QSA, T4 MoE)", SyntheticProfile::HrnaxS1),
    ];

    let tok_seq = |n: usize, seed: usize| -> Vec<u32> {
        (0..n)
            .map(|i| ((i * 137 + seed * 31 + 19) % 248_000) as u32)
            .collect()
    };
    let p2048 = tok_seq(2048, 1);
    let p4096 = tok_seq(4096, 2);
    let p8192 = tok_seq(8192, 3);
    let p128 = tok_seq(128, 4);
    let chain8 = [42u32, 107, 513, 2049, 8191, 16385, 32769, 65537];

    for (label, profile) in profiles {
        println!(
            "\n================================================================================"
        );
        println!("TIER-1 PREFILL WAVE 40L MATRIX — {label} (0 real weights)");
        println!(
            "================================================================================"
        );
        let backend = Arc::new(metal().expect("Metal backend"));
        let model = build_synthetic_40l_qwen4(
            Arc::clone(&backend),
            profile,
            KvDtype::Q8,
            Elem::BF16,
            135_168,
            8192,
        )
        .expect("build 40L model");
        let res_gib: f64 = backend
            .residency_sets()
            .iter()
            .map(|&(_, b, _)| b as f64)
            .sum::<f64>()
            / (1024.0 * 1024.0 * 1024.0);
        println!(
            "Built 40L model | weight_residency={res_gib:.2} GiB | act=BF16 kv=Q8 max_chunk=8192"
        );

        // A. Dense single-chunk prefill at M = 2048, 4096, 8192 (pos0 = 0), plus 4096/8192 chunked
        //    comparison (2×2048 vs 1×4096, 4×2048 vs 2×4096 vs 1×8192).
        {
            let mut st = model.new_state(8192).expect("new_state(8192)");
            for (m_lbl, prompt) in [
                ("M=2048", p2048.as_slice()),
                ("M=4096", p4096.as_slice()),
                ("M=8192", p8192.as_slice()),
            ] {
                let sc0 = model.scratch_stats();
                model.reset_state(&mut st).unwrap();
                model.prefill(&mut st, prompt).expect("warmup prefill");
                let mut walls = Vec::with_capacity(3);
                let mut gpus = Vec::with_capacity(3);
                for _ in 0..3 {
                    model.reset_state(&mut st).unwrap();
                    let t0 = Instant::now();
                    model.prefill(&mut st, prompt).expect("timed prefill");
                    walls.push(t0.elapsed().as_secs_f64() * 1e3);
                    gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
                }
                let wall = median(walls);
                let gpu = median(gpus);
                let sc1 = model.scratch_stats();
                let delta_mib = sc1.allocated_bytes.saturating_sub(sc0.allocated_bytes) as f64
                    / (1024.0 * 1024.0);
                let n = prompt.len() as f64;
                println!(
                    "  SINGLE {m_lbl}: wall={wall:7.1} ms ({:6.0} p-tok/s) | gpu={gpu:7.1} ms ({:6.0} p-tok/s) | delta_scratch={delta_mib:6.1} MiB ({} new bufs)",
                    n * 1000.0 / wall,
                    n * 1000.0 / gpu,
                    sc1.allocated.saturating_sub(sc0.allocated),
                );
            }
        }

        // B. Full 40L long-context sparse prefill: M=2048 chunk arriving at ctx = 2K, 8K, 32K, 128K,
        //    plus M=4096 chunk arriving at ctx = 32K, 128K (vs 2×M=2048!).
        {
            let mut st_long = model.new_state(135_168).expect("new_state(135168)");
            // Seed non-zero KV + indexer k_groups up to 131,072 ONCE (~0.2s) to prevent zero-page compression!
            seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 131_072, 2048)
                .expect("seed 128K synthetic KV");
            for ctx in [2048u32, 8192, 32_768, 131_072] {
                seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 0, ctx).unwrap();
                model.prefill(&mut st_long, &p2048).expect("warmup longctx");
                let mut walls = Vec::with_capacity(3);
                let mut gpus = Vec::with_capacity(3);
                for _ in 0..3 {
                    seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 0, ctx).unwrap();
                    let t0 = Instant::now();
                    model.prefill(&mut st_long, &p2048).expect("timed longctx");
                    walls.push(t0.elapsed().as_secs_f64() * 1e3);
                    gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
                }
                let wall = median(walls);
                let gpu = median(gpus);
                println!(
                    "  LONGCTX M=2048 @ ctx={ctx:6}: wall={wall:7.1} ms ({:6.0} p-tok/s) | gpu={gpu:7.1} ms ({:6.0} p-tok/s)",
                    2_048_000.0 / wall,
                    2_048_000.0 / gpu,
                );
            }
            for ctx in [32_768u32, 131_072] {
                seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 0, ctx).unwrap();
                model
                    .prefill(&mut st_long, &p4096)
                    .expect("warmup longctx 4k");
                let mut walls = Vec::with_capacity(3);
                let mut gpus = Vec::with_capacity(3);
                for _ in 0..3 {
                    seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 0, ctx).unwrap();
                    let t0 = Instant::now();
                    model
                        .prefill(&mut st_long, &p4096)
                        .expect("timed longctx 4k");
                    walls.push(t0.elapsed().as_secs_f64() * 1e3);
                    gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
                }
                let wall = median(walls);
                let gpu = median(gpus);
                println!(
                    "  LONGCTX M=4096 @ ctx={ctx:6}: wall={wall:7.1} ms ({:6.0} p-tok/s) | gpu={gpu:7.1} ms ({:6.0} p-tok/s)",
                    4_096_000.0 / wall,
                    4_096_000.0 / gpu,
                );
            }
        }

        // C. Decode & verify regression + strict 40L M=8 == M=1 0-ULP check.
        {
            let mut st_ref = model.new_state(4608).expect("st_ref");
            let mut st_ver = model.new_state(4608).expect("st_ver");
            model.prefill(&mut st_ref, &p128[..32]).unwrap();
            model.prefill(&mut st_ver, &p128[..32]).unwrap();
            let ver_out = model.verify_chain(&mut st_ver, &chain8, None).unwrap();
            for (j, &tok) in chain8.iter().enumerate() {
                model.decode_step(&mut st_ref, tok).unwrap();
                let r_bits: Vec<u32> = model
                    .logits_f32(&st_ref)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let v_bits: Vec<u32> = ver_out
                    .logits_row_f32(backend.as_ref(), j as u32)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(
                    v_bits, r_bits,
                    "{label}: 40L M=8 verify row {j} must be 0-ULP identical to M=1 decode!"
                );
            }

            // M=1 dense decode (ctx ~ 150)
            model.reset_state(&mut st_ref).unwrap();
            model.prefill(&mut st_ref, &p128).unwrap();
            for w in 0..5u32 {
                model.decode_step(&mut st_ref, 100 + w).unwrap();
            }
            let mut m1_w = Vec::with_capacity(21);
            let mut m1_g = Vec::with_capacity(21);
            for i in 0..21u32 {
                let t0 = Instant::now();
                model.decode_step(&mut st_ref, 200 + i).unwrap();
                m1_w.push(t0.elapsed().as_secs_f64() * 1e3);
                m1_g.push(backend.last_batch_timing().gpu_seconds * 1e3);
            }
            let m1_wall = median(m1_w);
            let m1_gpu = median(m1_g);

            // M=1 sparse decode (ctx ~ 4100)
            seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_ref, 4096, 4096).unwrap();
            for w in 0..3u32 {
                model.decode_step(&mut st_ref, 800 + w).unwrap();
            }
            let mut sp_w = Vec::with_capacity(15);
            let mut sp_g = Vec::with_capacity(15);
            for i in 0..15u32 {
                let t0 = Instant::now();
                model.decode_step(&mut st_ref, 900 + i).unwrap();
                sp_w.push(t0.elapsed().as_secs_f64() * 1e3);
                sp_g.push(backend.last_batch_timing().gpu_seconds * 1e3);
            }
            let sp_wall = median(sp_w);
            let sp_gpu = median(sp_g);

            // M=8 verify (9 rounds)
            let mut m8_w = Vec::with_capacity(9);
            let mut m8_g = Vec::with_capacity(9);
            for r in 0..9u32 {
                model.reset_state(&mut st_ver).unwrap();
                model.prefill(&mut st_ver, &p128[..32]).unwrap();
                let c: Vec<u32> = chain8.iter().map(|&x| x + r).collect();
                let t0 = Instant::now();
                let _ = model.verify_chain(&mut st_ver, &c, None).unwrap();
                m8_w.push(t0.elapsed().as_secs_f64() * 1e3);
                m8_g.push(backend.last_batch_timing().gpu_seconds * 1e3);
            }
            let m8_wall = median(m8_w);
            let m8_gpu = median(m8_g);

            println!(
                "  DECODE M=1 dense (ctx~150):  wall={m1_wall:5.2} ms ({:5.1} tok/s) | gpu={m1_gpu:5.2} ms ({:5.1} tok/s)",
                1000.0 / m1_wall,
                1000.0 / m1_gpu,
            );
            println!(
                "  DECODE M=1 sparse (ctx~4100): wall={sp_wall:5.2} ms ({:5.1} tok/s) | gpu={sp_gpu:5.2} ms ({:5.1} tok/s)",
                1000.0 / sp_wall,
                1000.0 / sp_gpu,
            );
            println!(
                "  VERIFY M=8 (40L):            wall={m8_wall:5.2} ms | gpu={m8_gpu:5.2} ms | 0-ULP=PASS (8×248,320 bitwise identical)",
            );
        }
    }
}

fn kl_div_f32(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let log_sm = |xs: &[f32]| -> (Vec<f64>, Vec<f64>) {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sh: Vec<f64> = xs.iter().map(|&v| f64::from(v) - m).collect();
        let exps: Vec<f64> = sh.iter().map(|&d| d.exp()).collect();
        let s: f64 = exps.iter().sum();
        let ls = s.ln();
        let p = exps.into_iter().map(|e| e / s).collect();
        let lp = sh.into_iter().map(|d| d - ls).collect();
        (p, lp)
    };
    let (p, lp) = log_sm(p_logits);
    let (_, lq) = log_sm(q_logits);
    p.iter()
        .zip(lp.iter())
        .zip(lq.iter())
        .map(|((&pi, &lpi), &lqi)| if pi > 0.0 { pi * (lpi - lqi) } else { 0.0 })
        .sum::<f64>()
        .max(0.0)
}

#[test]
#[ignore = "Tier-2 block-scaled MoE-only INT8-act 40L M5 Max speed + 40L KL matrix (0 real weights)"]
fn synthetic_40l_prefill_t2_matrix() {
    use hrnax_kernels::PrefillMoeI8Mode;

    let profiles = [
        (
            "Q1-DL1 (dl1_4.5b + BF16 Trunk)",
            SyntheticProfile::HrnaxQ1Dl1,
        ),
        (
            "Q1-Final (T6 MoE + BF16 Trunk)",
            SyntheticProfile::HrnaxQ1Final,
        ),
        ("S1 (T4 MoE + T8 Trunk)", SyntheticProfile::HrnaxS1),
    ];

    let tok_seq = |n: usize, seed: usize| -> Vec<u32> {
        (0..n)
            .map(|i| ((i * 137 + seed * 31 + 19) % 248_000) as u32)
            .collect()
    };
    let p256 = tok_seq(256, 7);
    let p2048 = tok_seq(2048, 1);
    let p4096 = tok_seq(4096, 2);
    let p8192 = tok_seq(8192, 3);
    let chain8 = [42u32, 107, 513, 2049, 8191, 16385, 32769, 65537];

    for (label, profile) in profiles {
        println!(
            "\n================================================================================"
        );
        println!("TIER-2 BLOCK-SCALED MoE-ONLY INT8 PREFILL 40L MATRIX — {label} (0 real weights)");
        println!(
            "================================================================================"
        );
        let backend = Arc::new(metal().expect("Metal backend"));
        let model = build_synthetic_40l_qwen4(
            Arc::clone(&backend),
            profile,
            KvDtype::Q8,
            Elem::BF16,
            135_168,
            8192,
        )
        .expect("build 40L model");

        // 0. Full-width 40L (H=2048, I=512, E=256, top_k=8, V=248320) synthetic end-to-end KL!
        {
            let mut st_kl = model.new_state(4096).expect("st_kl");
            model.set_prefill_moe_i8(PrefillMoeI8Mode::Off);
            model.prefill(&mut st_kl, &p256).unwrap();
            let ref_logits = model.logits_f32(&st_kl).unwrap();
            let ref_top1 = model_qwen4::argmax(&ref_logits);
            println!("  [40L FULL-WIDTH KL @ M=256 vs Tier-1 Off (V=248,320)]");
            for mode in [
                PrefillMoeI8Mode::Row,
                PrefillMoeI8Mode::B256,
                PrefillMoeI8Mode::B128,
                PrefillMoeI8Mode::B256Dn128,
                PrefillMoeI8Mode::B256DnF16,
                PrefillMoeI8Mode::B128DnF16,
            ] {
                model.set_prefill_moe_i8(mode);
                model.reset_state(&mut st_kl).unwrap();
                model.prefill(&mut st_kl, &p256).unwrap();
                let got = model.logits_f32(&st_kl).unwrap();
                let kl = kl_div_f32(&ref_logits, &got);
                let ma = model_qwen4::max_abs_diff(&ref_logits, &got);
                let top1 = model_qwen4::argmax(&got);
                println!(
                    "    {:<11} : kl={kl:.4e} | max_abs={ma:.4e} | top1={top1} (ref={ref_top1}, match={})",
                    mode.name(),
                    top1 == ref_top1
                );
            }
        }

        // 1. Isolated 40L MoE-only stage breakdown (ms & effective TOP/s on routed+shared 40L FLOPs).
        //    Routed MoE FLOPs across 40L = 40 * 2 * (8 * M) * (2048*1024 + 512*2048) = 2.01326592e9 * M.
        //    Shared expert FLOPs across 40L = 40 * 2 * M * (3 * 2048 * 512) = 2.51658240e8 * M.
        println!("  [40L MoE-ONLY STAGE BREAKDOWN (routed+shared, Metal gpu_ms)]");
        for &m_rows in &[2048u32, 4096, 8192] {
            let routed_top =
                40.0 * 2.0 * (8.0 * f64::from(m_rows)) * (2048.0 * 1024.0 + 512.0 * 2048.0) / 1e12;
            let modes: &[PrefillMoeI8Mode] = if m_rows == 8192 {
                &[
                    PrefillMoeI8Mode::Off,
                    PrefillMoeI8Mode::B256,
                    PrefillMoeI8Mode::B128,
                ]
            } else {
                &[
                    PrefillMoeI8Mode::Off,
                    PrefillMoeI8Mode::Row,
                    PrefillMoeI8Mode::B256,
                    PrefillMoeI8Mode::B128,
                    PrefillMoeI8Mode::B256Dn128,
                    PrefillMoeI8Mode::B256DnF16,
                    PrefillMoeI8Mode::B128DnF16,
                ]
            };
            let mut off_ms = 0.0;
            for &mode in modes {
                model.set_prefill_moe_i8(mode);
                let ms = profile_40l_moe_only_ms(&model, m_rows).expect("moe only");
                if mode == PrefillMoeI8Mode::Off {
                    off_ms = ms;
                }
                let eff_tops = routed_top / (ms * 1e-3);
                println!(
                    "    M={m_rows:4} {:<11}: moe_gpu={ms:6.2} ms | eff_routed={eff_tops:5.1} TOP/s | vs Off: {:+.1} ms ({:.2}x)",
                    mode.name(),
                    ms - off_ms,
                    off_ms / ms,
                );
            }
        }

        // 2. Dense single-chunk 40L prefill at M = 2048, 4096, 8192 (Off vs B256 vs B128 + hybrids at 2K/4K).
        println!("  [40L END-TO-END DENSE PREFILL (pos0 = 0)]");
        {
            let mut st = model.new_state(8192).expect("new_state(8192)");
            for (m_lbl, prompt) in [
                ("M=2048", p2048.as_slice()),
                ("M=4096", p4096.as_slice()),
                ("M=8192", p8192.as_slice()),
            ] {
                let modes: &[PrefillMoeI8Mode] = if prompt.len() == 8192 {
                    &[
                        PrefillMoeI8Mode::Off,
                        PrefillMoeI8Mode::B256,
                        PrefillMoeI8Mode::B128,
                    ]
                } else {
                    &[
                        PrefillMoeI8Mode::Off,
                        PrefillMoeI8Mode::B256,
                        PrefillMoeI8Mode::B128,
                        PrefillMoeI8Mode::B256Dn128,
                        PrefillMoeI8Mode::B128DnF16,
                    ]
                };
                for &mode in modes {
                    model.set_prefill_moe_i8(mode);
                    let sc0 = model.scratch_stats();
                    model.reset_state(&mut st).unwrap();
                    model.prefill(&mut st, prompt).expect("warmup");
                    let mut walls = Vec::with_capacity(3);
                    let mut gpus = Vec::with_capacity(3);
                    for _ in 0..3 {
                        model.reset_state(&mut st).unwrap();
                        let t0 = Instant::now();
                        model.prefill(&mut st, prompt).expect("timed");
                        walls.push(t0.elapsed().as_secs_f64() * 1e3);
                        gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
                    }
                    let wall = median(walls);
                    let gpu = median(gpus);
                    let sc1 = model.scratch_stats();
                    let delta_mib = sc1.allocated_bytes.saturating_sub(sc0.allocated_bytes) as f64
                        / (1024.0 * 1024.0);
                    let peak_mib = sc1.allocated_bytes as f64 / (1024.0 * 1024.0);
                    let n = prompt.len() as f64;
                    println!(
                        "    {m_lbl} {:<11}: wall={wall:7.1} ms ({:6.0} p-tok/s) | gpu={gpu:7.1} ms ({:6.0} p-tok/s) | pool={peak_mib:6.1} MiB (+{delta_mib:5.1} MiB)",
                        mode.name(),
                        n * 1000.0 / wall,
                        n * 1000.0 / gpu,
                    );
                }
            }
        }

        // 3. Long-context 40L sparse prefill: M=2048 and M=4096 @ ctx = 8K, 32K, 128K (Off vs B256 vs B128).
        println!("  [40L LONG-CONTEXT SPARSE PREFILL (Q8 KV, non-zero seeded)]");
        {
            let mut st_long = model.new_state(135_168).expect("new_state(135168)");
            seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 131_072, 8192)
                .expect("seed 128K");
            for (m_lbl, prompt) in [("M=2048", p2048.as_slice()), ("M=4096", p4096.as_slice())] {
                for ctx in [8192u32, 32_768, 131_072] {
                    for mode in [
                        PrefillMoeI8Mode::Off,
                        PrefillMoeI8Mode::B256,
                        PrefillMoeI8Mode::B128,
                    ] {
                        model.set_prefill_moe_i8(mode);
                        seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 0, ctx).unwrap();
                        model.prefill(&mut st_long, prompt).expect("warmup longctx");
                        let mut walls = Vec::with_capacity(3);
                        let mut gpus = Vec::with_capacity(3);
                        for _ in 0..3 {
                            seed_synthetic_qsa_ctx(backend.as_ref(), &mut st_long, 0, ctx).unwrap();
                            let t0 = Instant::now();
                            model.prefill(&mut st_long, prompt).expect("timed longctx");
                            walls.push(t0.elapsed().as_secs_f64() * 1e3);
                            gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
                        }
                        let wall = median(walls);
                        let gpu = median(gpus);
                        let n = prompt.len() as f64;
                        println!(
                            "    {m_lbl} @ ctx={ctx:6} {:<6}: wall={wall:7.1} ms ({:6.0} p-tok/s) | gpu={gpu:7.1} ms ({:6.0} p-tok/s)",
                            mode.name(),
                            n * 1000.0 / wall,
                            n * 1000.0 / gpu,
                        );
                    }
                }
            }
        }

        // 4. Verify 40L M=8 == M=1 0-ULP on default Off AND confirm B128 leaves M=8 0-ULP identical!
        {
            model.set_prefill_moe_i8(PrefillMoeI8Mode::Off);
            let mut st_ref = model.new_state(4608).expect("st_ref");
            let mut st_ver = model.new_state(4608).expect("st_ver");
            model.prefill(&mut st_ref, &p256[..32]).unwrap();
            model.prefill(&mut st_ver, &p256[..32]).unwrap();
            let ver_off = model.verify_chain(&mut st_ver, &chain8, None).unwrap();
            let mut ref_bits_all = Vec::with_capacity(8);
            for (j, &tok) in chain8.iter().enumerate() {
                model.decode_step(&mut st_ref, tok).unwrap();
                let r_bits: Vec<u32> = model
                    .logits_f32(&st_ref)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let v_bits: Vec<u32> = ver_off
                    .logits_row_f32(backend.as_ref(), j as u32)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(v_bits, r_bits, "{label}: 40L Off M=8 row {j} != M=1 0-ULP");
                ref_bits_all.push(r_bits);
            }
            model.set_prefill_moe_i8(PrefillMoeI8Mode::B128);
            model.reset_state(&mut st_ver).unwrap();
            model.prefill(&mut st_ver, &p256[..32]).unwrap();
            let ver_b128 = model.verify_chain(&mut st_ver, &chain8, None).unwrap();
            for (j, expected) in ref_bits_all.iter().enumerate() {
                let v_bits: Vec<u32> = ver_b128
                    .logits_row_f32(backend.as_ref(), j as u32)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(
                    v_bits, *expected,
                    "{label}: 40L B128 must leave M=8 0-ULP identical to Off"
                );
            }
            println!(
                "  VERIFY 40L M=8 == M=1 0-ULP (Off & B128): PASS (8×248,320 bitwise identical)"
            );
        }
    }
}

fn print_exact_v6_bills() {
    let cfg = Qwen4Config::full_35b_a3b();
    let ple_q8_bytes = (19.65 * GIB as f64).round() as u64;
    let dflash_bytes = (0.48 * GIB as f64).round() as u64;

    let cases: [(&str, V6Layout, bool, u64, Qwen4BillParams); 5] = [
        (
            "S1-32G P1 Compact (mmap PLE, 1×128K Q8 KV, no ViT/DFlash)",
            V6Layout::qwen4_s1_32g(),
            false,
            0,
            Qwen4BillParams::profile_32g_compact(),
        ),
        (
            "S1-32G P2 Vision+DFlash2 (mmap PLE, 1×128K Q8 KV)",
            V6Layout::qwen4_s1_32g(),
            true,
            dflash_bytes,
            Qwen4BillParams::profile_32g_vision_draft(),
        ),
        (
            "Q1-128G (T8 Head) P3 Daily (Resident Q8 PLE, 2×256K Q8 KV)",
            V6Layout::qwen4_q1_128g(false),
            true,
            dflash_bytes,
            Qwen4BillParams::profile_128g_daily(),
        ),
        (
            "Q1-128G (T8 Head) P4 1M (Resident Q8 PLE, 1×1M Q8 KV)",
            V6Layout::qwen4_q1_128g(false),
            true,
            dflash_bytes,
            Qwen4BillParams::profile_128g_1m(),
        ),
        (
            "Q1-128G (BF16 DeltaNet+QSA) P4 1M (mmap PLE, 1×1M Q8 KV)",
            V6Layout::qwen4_q1_128g(true),
            true,
            dflash_bytes,
            Qwen4BillParams {
                ple_mode: PleMode::Mmap,
                ..Qwen4BillParams::profile_128g_1m()
            },
        ),
    ];

    println!("\n======================================================================");
    println!("EXACT HRNAX-V6 PREFLIGHT GPU BYTE BILLS (Qwen4-35B-A3B, 0 real weights)");
    println!("======================================================================");
    for (name, layout, vis, drafter, params) in cases {
        let (w, bud) = hrnax_v6_weight_bytes(&cfg, &layout, vis, ple_q8_bytes, drafter);
        let bill = compute_bill(&cfg, w, params);
        println!(
            "{name}:\n  tensors={} | attn={:.3} GiB | experts={:.3} GiB | head={:.3} GiB | embed={:.3} GiB | plain={:.3} GiB | vision={:.3} GiB\n  core_gpu={:.3} GiB ({} B) | gpu_weights={:.3} GiB | ple_wired={:.3} GiB | rec={:.2} MiB | kv+idx={:.3} GiB | snap={:.2} MiB | scratch={:.2} GiB => TOTAL_WIRED={:.3} GiB",
            bud.tensor_count,
            bud.attention_bytes as f64 / GIB as f64,
            bud.experts_bytes as f64 / GIB as f64,
            bud.head_bytes as f64 / GIB as f64,
            bud.embed_bytes as f64 / GIB as f64,
            bud.plain_text_bytes as f64 / GIB as f64,
            bud.vision_bytes as f64 / GIB as f64,
            w.core_bytes as f64 / GIB as f64,
            w.core_bytes,
            bill.gpu_weights_bytes as f64 / GIB as f64,
            bill.ple_wired_bytes as f64 / GIB as f64,
            bill.recurrent_state_mib(),
            bill.kv_and_indexer_bytes as f64 / GIB as f64,
            bill.rollback_snapshot_bytes as f64 / (1024.0 * 1024.0),
            bill.scratch_and_safety_bytes as f64 / GIB as f64,
            bill.total_wired_gib(),
        );
    }
}

fn structural_profile(label: &str, profile: SyntheticProfile) {
    println!("\n======================================================================");
    println!("QWEN4-35B-A3B STRUCTURAL 40L AUDIT (NON-TIMED) — {label}");
    println!("======================================================================");

    let backend = Arc::new(metal().expect("Metal backend"));
    let model = build_synthetic_40l_qwen4(
        Arc::clone(&backend),
        profile,
        KvDtype::Q8,
        Elem::BF16,
        4608,
        2048,
    )
    .expect("build synthetic 40L model");
    let res_sets = backend.residency_sets();
    let total_res_gib: f64 =
        res_sets.iter().map(|&(_, b, _)| b as f64).sum::<f64>() / (1024.0 * 1024.0 * 1024.0);
    println!(
        "Built 40L synthetic model | residency={total_res_gib:.2} GiB | act={:?} kv=Q8",
        model.act_dtype(),
    );

    let mut st = model.new_state(4608).expect("new_state(4608)");
    let prompt_128: Vec<u32> = (0..128).map(|i| ((i * 97 + 13) % 248_000) as u32).collect();
    model.prefill(&mut st, &prompt_128).expect("prefill 128");

    // 1. Exact M=1 dense decode (ctx=129) launch counts + Metal dispatches/barriers.
    let _ = model.take_launch_counts();
    model.decode_step(&mut st, 777).expect("decode M=1 dense");
    let lt_dense = backend.last_batch_timing();
    let (q_l, h_l, o_l) = model.take_launch_counts();
    let q_sum: u64 = q_l.values().sum();
    let h_sum: u64 = h_l.values().sum();
    let o_sum: u64 = o_l.values().sum();
    println!(
        "M=1 DENSE (ctx={}): metal_dispatches={} metal_barriers={} | qwen4={} hrnax={} ops={} (sum={})",
        st.seq_len(),
        lt_dense.dispatches,
        lt_dense.barriers,
        q_sum,
        h_sum,
        o_sum,
        q_sum + h_sum + o_sum
    );
    println!("  qwen4 kernels: {q_l:?}");
    println!("  hrnax kernels: {h_l:?}");
    println!("  ops kernels:   {o_l:?}");

    // 2. Exact M=8 verify_chain dispatches/barriers + 40L 0-ULP check (8 x 248,320 logits!).
    let mut st_ref = model.new_state(4608).expect("st_ref");
    let mut st_ver = model.new_state(4608).expect("st_ver");
    model
        .prefill(&mut st_ref, &prompt_128[..32])
        .expect("ref prefill");
    model
        .prefill(&mut st_ver, &prompt_128[..32])
        .expect("ver prefill");
    let chain8 = [42u32, 107, 513, 2049, 8191, 16385, 32769, 65537];
    let _ = model.take_launch_counts();
    let ver_out = model
        .verify_chain(&mut st_ver, &chain8, None)
        .expect("verify 8");
    let lt_m8 = backend.last_batch_timing();
    let (q8, h8, o8) = model.take_launch_counts();
    for (j, &tok) in chain8.iter().enumerate() {
        model.decode_step(&mut st_ref, tok).expect("ref decode");
        let r_bits: Vec<u32> = model
            .logits_f32(&st_ref)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let v_bits: Vec<u32> = ver_out
            .logits_row_f32(backend.as_ref(), j as u32)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            v_bits, r_bits,
            "{label}: 40L M=8 verify row {j} must be 0-ULP identical to M=1 decode!"
        );
    }
    println!(
        "M=8 VERIFY (40L): metal_dispatches={} metal_barriers={} | qwen4={} hrnax={} ops={} | 0-ULP=PASS (8×248,320=1,986,560 logits bitwise identical)",
        lt_m8.dispatches,
        lt_m8.barriers,
        q8.values().sum::<u64>(),
        h8.values().sum::<u64>(),
        o8.values().sum::<u64>(),
    );
    drop(st_ref);
    drop(st_ver);

    // 3. Single M=2048 prefill -> exact peak ScratchPool MiB, then extend to ctx=4096 for sparse M=1 counts.
    let prompt_2048: Vec<u32> = (0..2048)
        .map(|i| ((i * 137 + 29) % 248_000) as u32)
        .collect();
    model.reset_state(&mut st).unwrap();
    model.prefill(&mut st, &prompt_2048).expect("prefill 2048");
    let sc = model.scratch_stats();
    println!(
        "PREFILL M=2048 (40L): scratch_alloc={:.1} MiB ({} bufs allocated, {} reused)",
        sc.allocated_bytes as f64 / (1024.0 * 1024.0),
        sc.allocated,
        sc.reused,
    );

    model
        .prefill(&mut st, &prompt_2048)
        .expect("prefill to 4096");
    let _ = model.take_launch_counts();
    model.decode_step(&mut st, 901).expect("decode M=1 sparse");
    let lt_sp = backend.last_batch_timing();
    let (qs, hs, os) = model.take_launch_counts();
    println!(
        "M=1 SPARSE (ctx={}): metal_dispatches={} metal_barriers={} | qwen4={} hrnax={} ops={}",
        st.seq_len(),
        lt_sp.dispatches,
        lt_sp.barriers,
        qs.values().sum::<u64>(),
        hs.values().sum::<u64>(),
        os.values().sum::<u64>(),
    );
    println!("  sparse qwen4 kernels: {qs:?}");
}

#[test]
#[ignore = "deterministic non-timed 40L dispatch/barrier/0-ULP/ScratchPool & v6 byte bill audit"]
fn synthetic_40l_qwen4_structural_audit() {
    print_exact_v6_bills();
    structural_profile("HRNAX-S1 (32G Profile)", SyntheticProfile::HrnaxS1);
    structural_profile("HRNAX-Q1 (128G Profile)", SyntheticProfile::HrnaxQ1);
    structural_profile("BF16 + Q7 Fusions", SyntheticProfile::Bf16);
}

fn build_synthetic_qwen4_dflash2_config() -> dflash::DrafterConfig {
    let p = dflash::Pin::QWEN4_35B_A3B;
    dflash::DrafterConfig {
        num_layers: p.num_layers,
        hidden: 2048,
        heads: p.heads,
        kv_heads: p.kv_heads,
        head_dim: p.head_dim,
        intermediate: p.intermediate,
        rms_eps: p.rms_eps as f32,
        rope_theta: p.rope_theta,
        sliding_window: p.sliding_window,
        vocab_size: 248_320,
        block_size: p.block_size,
        conv_group: p.conv_group,
        selector_rank: p.selector_rank,
        selector_top_k: p.selector_top_k,
        mask_id: model_qwen4::QWEN4_35B_MASK_ID,
        tap_ids: model_qwen4::QWEN4_35B_TAP_IDS.to_vec(),
        softcap: None,
        is_causal: true,
        valid_vocab: 248_320,
    }
}

fn build_synthetic_drafter(
    model: &model_qwen4::Qwen4Model<MetalBackend>,
    dtype: dflash::DrafterWeightDtype,
) -> dflash::GpuDrafter<MetalBackend> {
    let cfg = build_synthetic_qwen4_dflash2_config();
    let max_elems = cfg.vocab_size * cfg.selector_rank;
    let mut pattern = vec![0u8; max_elems * 2];
    // Deterministic small non-zero BF16 values (~0.015625 = 0x3c80, ~-0.015625 = 0xbc80)
    for (i, chunk) in pattern.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let bits: u16 = if (i % 3) == 0 {
            0x3c80
        } else if (i % 3) == 1 {
            0xbc80
        } else {
            0x3c00
        };
        chunk.copy_from_slice(&bits.to_le_bytes());
    }
    let h = cfg.hidden;
    let crows = cfg.conv_projection_rows();
    let dw =
        dflash::DeviceWeights::upload_with_dtype(model.backend().as_ref(), &cfg, dtype, |name| {
            let elems = if name.ends_with("input_layernorm.weight")
                || name.ends_with("post_attention_layernorm.weight")
                || name == "hidden_norm.weight"
                || name == "norm.weight"
            {
                h
            } else if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight") {
                cfg.head_dim
            } else if name.ends_with("q_proj.weight") || name.ends_with("o_proj.weight") {
                cfg.q_width() * h
            } else if name.ends_with("k_proj.weight") || name.ends_with("v_proj.weight") {
                cfg.kv_width() * h
            } else if name.ends_with("gate_proj.weight")
                || name.ends_with("up_proj.weight")
                || name.ends_with("down_proj.weight")
            {
                cfg.intermediate * h
            } else if name.ends_with("base_kernel") {
                4 * h
            } else if name.ends_with("kernel_projection.weight") {
                crows * h
            } else if name == "fc.weight" {
                h * cfg.tap_row()
            } else if name.ends_with("hidden_projection.weight") {
                cfg.selector_rank * h
            } else if name.ends_with("codebook") {
                cfg.vocab_size * cfg.selector_rank
            } else {
                panic!("unexpected synthetic drafter tensor: {name}");
            };
            std::borrow::Cow::Borrowed(&pattern[..elems * 2])
        })
        .expect("upload synthetic drafter");
    let kit = dflash::Kit::new(Arc::clone(model.ops()));
    let drafter = dflash::GpuDrafter::new(kit, cfg, dw);
    drafter.warm_decode_pipelines().expect("warm drafter");
    drafter
}

fn audit_dflash2_profile(
    label: &str,
    profile: SyntheticProfile,
    df_dtype: dflash::DrafterWeightDtype,
) {
    println!("\n======================================================================");
    println!("QWEN4 + DFLASH2 FULL-ROUND AUDIT — {label} | drafter={df_dtype:?} (0 real weights)");
    println!("======================================================================");
    let backend = Arc::new(metal().expect("Metal backend"));
    let model = build_synthetic_40l_qwen4(
        Arc::clone(&backend),
        profile,
        KvDtype::Q8,
        Elem::BF16,
        4608,
        2048,
    )
    .expect("build synthetic 40L");
    let drafter = build_synthetic_drafter(&model, df_dtype);
    let target = model_qwen4::Qwen4DraftTarget::from_drafter_cfg(&model, &drafter.cfg);

    let mut st = model.new_state(4608).expect("new_state");
    let mut snap = model.alloc_recurrent_snapshot(&st).expect("alloc snap");
    let mut ring = drafter.new_ring().expect("new_ring");
    let mut taps =
        model_qwen4::Qwen4TapBufs::for_drafter(backend.as_ref(), &drafter.cfg, 512).expect("taps");
    let draft_bufs = dflash::DraftBufs::alloc(backend.as_ref(), &drafter.cfg).expect("draft_bufs");

    // Prefill 256 tokens into model + ring
    let prompt_256: Vec<u32> = (0..256).map(|i| ((i * 97 + 13) % 248_000) as u32).collect();
    model
        .prefill_with_ring(&mut st, &prompt_256, true, &drafter, &mut ring, &mut taps)
        .expect("prefill_with_ring 256");

    // Warmup all paths
    let root = 42u32;
    let _ = drafter
        .draft_chain_into(&target, &ring, &draft_bufs, root, u64::from(st.pos()), 7)
        .expect("warmup draft");
    let chain8 = [42u32, 107, 513, 2049, 8191, 16385, 32769, 65537];
    let _ = model
        .verify_chain_into(&mut st, &mut snap, &chain8, Some(&mut taps))
        .expect("warmup verify");
    model
        .commit_accepted_with_ring(
            &mut st,
            &snap,
            256,
            &chain8[..5],
            &drafter,
            &mut ring,
            &taps,
        )
        .expect("warmup commit");

    // 1. Snapshot alone (63.11 MiB)
    let mut snap_walls = Vec::new();
    let mut snap_gpus = Vec::new();
    for _ in 0..11 {
        let t0 = Instant::now();
        model.snapshot_recurrent_into(&st, &mut snap).unwrap();
        snap_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        snap_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
    }
    let lt_snap = backend.last_batch_timing();
    println!(
        "  snapshot_recurrent_into (63.11 MiB): wall={:.2} ms | gpu={:.2} ms | disp={} bar={}",
        median(snap_walls),
        median(snap_gpus),
        lt_snap.dispatches,
        lt_snap.barriers,
    );

    // 2. Draft alone (m=7, ring=261) + breakdown (block vs readout)
    let anchor = u64::from(st.pos());
    let mut d_walls = Vec::new();
    let mut d_gpus = Vec::new();
    let mut d_encs = Vec::new();
    for i in 0..11u32 {
        let t0 = Instant::now();
        let _ = drafter
            .draft_chain_into(&target, &ring, &draft_bufs, 100 + i, anchor, 7)
            .unwrap();
        d_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        let lt = backend.last_batch_timing();
        d_gpus.push(lt.gpu_seconds * 1e3);
        d_encs.push(lt.encode_seconds * 1e3);
    }
    let lt_d = backend.last_batch_timing();
    let d_wall = median(d_walls);
    let d_gpu = median(d_gpus);
    println!(
        "  draft_chain_into (m=7, ring={}):    wall={d_wall:.2} ms | gpu={d_gpu:.2} ms | enc={:.2} ms | disp={} bar={}",
        ring.len(),
        median(d_encs),
        lt_d.dispatches,
        lt_d.barriers,
    );

    // Sub-breakdown: 5L block vs readout (lm_head + topk + edges)
    let mut blk_gpus = Vec::new();
    let mut rdo_gpus = Vec::new();
    let hidden = draft_bufs.hidden_for(8);
    let rbufs = draft_bufs.readout_for(7);
    for _ in 0..9 {
        let mut batch = backend.begin();
        let x0 = model
            .ops()
            .scratch(&mut batch, Elem::BF16, 8 * 2048)
            .unwrap();
        dflash::DraftTargetGpu::embed_gpu(
            &target,
            model.ops(),
            &mut batch,
            &[42, 248077, 248077, 248077, 248077, 248077, 248077, 248077],
            &x0,
        )
        .unwrap();
        drafter
            .block(&mut batch, &ring, &x0, 8, 8, anchor, &hidden)
            .unwrap();
        let t = backend.commit(batch);
        backend.wait(t).unwrap();
        blk_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);

        let mut batch = backend.begin();
        drafter
            .readout(&mut batch, &target, &hidden, 42, &rbufs)
            .unwrap();
        let t = backend.commit(batch);
        backend.wait(t).unwrap();
        rdo_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
    }
    println!(
        "    -> draft sub-breakdown: 5L block gpu={:.2} ms | readout (m=7 lm_head+topk+edges) gpu={:.2} ms",
        median(blk_gpus),
        median(rdo_gpus),
    );

    // 3. Verify_chain_into (reusable snap + taps, zero alloc!) + commit_accepted_with_ring (keep=5 & keep=8)
    let mut v_walls = Vec::new();
    let mut v_gpus = Vec::new();
    let mut v_encs = Vec::new();
    let mut c5_walls = Vec::new();
    let mut c5_gpus = Vec::new();
    let mut c8_walls = Vec::new();
    let mut c8_gpus = Vec::new();
    for r in 0..9u32 {
        let pos0 = st.pos();
        let c: Vec<u32> = chain8.iter().map(|&x| x + r).collect();
        let t0 = Instant::now();
        let _ = model
            .verify_chain_into(&mut st, &mut snap, &c, Some(&mut taps))
            .unwrap();
        v_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        let lt_v = backend.last_batch_timing();
        v_gpus.push(lt_v.gpu_seconds * 1e3);
        v_encs.push(lt_v.encode_seconds * 1e3);

        let t1 = Instant::now();
        model
            .commit_accepted_with_ring(&mut st, &snap, pos0, &c[..5], &drafter, &mut ring, &taps)
            .unwrap();
        c5_walls.push(t1.elapsed().as_secs_f64() * 1e3);
        c5_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
    }
    let lt_c5 = backend.last_batch_timing();
    for r in 0..5u32 {
        let pos0 = st.pos();
        let c: Vec<u32> = chain8.iter().map(|&x| x + 100 + r).collect();
        let _ = model
            .verify_chain_into(&mut st, &mut snap, &c, Some(&mut taps))
            .unwrap();
        let t1 = Instant::now();
        model
            .commit_accepted_with_ring(&mut st, &snap, pos0, &c[..8], &drafter, &mut ring, &taps)
            .unwrap();
        c8_walls.push(t1.elapsed().as_secs_f64() * 1e3);
        c8_gpus.push(backend.last_batch_timing().gpu_seconds * 1e3);
    }
    let v_wall = median(v_walls);
    let v_gpu = median(v_gpus);
    let c5_wall = median(c5_walls);
    let c5_gpu = median(c5_gpus);
    let c8_wall = median(c8_walls);
    let c8_gpu = median(c8_gpus);
    println!(
        "  verify_chain_into (M=8, zero-alloc): wall={v_wall:.2} ms | gpu={v_gpu:.2} ms | enc={:.2} ms",
        median(v_encs),
    );
    println!(
        "  commit_with_ring (keep=5 partial):   wall={c5_wall:.2} ms | gpu={c5_gpu:.2} ms | disp={} bar={}",
        lt_c5.dispatches, lt_c5.barriers,
    );
    println!("  commit_with_ring (keep=8 full):      wall={c8_wall:.2} ms | gpu={c8_gpu:.2} ms",);

    // 4 & 5. Controlled A/B on IDENTICAL token sequence from identical pos=256 state (zero routing confound!)
    model.reset_state(&mut st).unwrap();
    ring.clear();
    model
        .prefill_with_ring(&mut st, &prompt_256, true, &drafter, &mut ring, &mut taps)
        .unwrap();
    let mut rd_walls = Vec::new();
    for r in 0..11u32 {
        let pos0 = st.pos();
        let t0 = Instant::now();
        let (drafts, _) = drafter
            .draft_chain_into(&target, &ring, &draft_bufs, 500 + r, u64::from(pos0), 7)
            .unwrap();
        let mut vt = Vec::with_capacity(8);
        vt.push(500 + r);
        vt.extend_from_slice(&drafts);
        let _ = model
            .verify_chain_into(&mut st, &mut snap, &vt, Some(&mut taps))
            .unwrap();
        model
            .commit_accepted_with_ring(&mut st, &snap, pos0, &vt[..5], &drafter, &mut ring, &taps)
            .unwrap();
        if r >= 2 {
            rd_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    let rd_wall = median(rd_walls);
    println!(
        "  FULL ROUND (sync draft+ver+com5):    wall={rd_wall:.2} ms/rd | @4.5={:.1} @5.0={:.1} @5.5={:.1} @6.0={:.1} tok/s",
        4500.0 / rd_wall,
        5000.0 / rd_wall,
        5500.0 / rd_wall,
        6000.0 / rd_wall,
    );

    model.reset_state(&mut st).unwrap();
    ring.clear();
    model
        .prefill_with_ring(&mut st, &prompt_256, true, &drafter, &mut ring, &mut taps)
        .unwrap();
    let mut pipe_walls = Vec::new();
    let mut pending_ticket = None;
    for r in 0..11u32 {
        let pos0 = st.pos();
        let t0 = Instant::now();
        let (drafts, _, prev_res) = drafter
            .draft_chain_into_after(
                &target,
                &ring,
                &draft_bufs,
                500 + r,
                u64::from(pos0),
                7,
                pending_ticket.take(),
            )
            .unwrap();
        prev_res.unwrap();
        let mut vt = Vec::with_capacity(8);
        vt.push(500 + r);
        vt.extend_from_slice(&drafts);
        let _ = model
            .verify_chain_into(&mut st, &mut snap, &vt, Some(&mut taps))
            .unwrap();
        pending_ticket = model
            .commit_accepted_with_ring_async(
                &mut st,
                &snap,
                pos0,
                &vt[..5],
                &drafter,
                &mut ring,
                &taps,
            )
            .unwrap();
        if r >= 2 {
            pipe_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        }
    }
    if let Some(t) = pending_ticket.take() {
        backend.wait(t).unwrap();
    }
    let pipe_wall = median(pipe_walls);
    println!(
        "  FULL ROUND (async pipelined com5):   wall={pipe_wall:.2} ms/rd | @4.5={:.1} @5.0={:.1} @5.5={:.1} @6.0={:.1} tok/s",
        4500.0 / pipe_wall,
        5000.0 / pipe_wall,
        5500.0 / pipe_wall,
        6000.0 / pipe_wall,
    );
}

#[test]
#[ignore = "synthetic 40L Qwen4 + 5L DFlash2 full-round timing audit (0 real weights)"]
fn synthetic_40l_qwen4_dflash2_round_audit() {
    audit_dflash2_profile(
        "HRNAX-Q1-Final (Shipped)",
        SyntheticProfile::HrnaxQ1Final,
        dflash::DrafterWeightDtype::Bf16,
    );
    audit_dflash2_profile(
        "HRNAX-Q1-Final (Shipped)",
        SyntheticProfile::HrnaxQ1Final,
        dflash::DrafterWeightDtype::Int8,
    );
    audit_dflash2_profile(
        "HRNAX-S1 (32G Profile)",
        SyntheticProfile::HrnaxS1,
        dflash::DrafterWeightDtype::Int8,
    );
}

#[test]
#[ignore = "synthetic 40L HRNAX-S1 + 5L INT8 DFlash2 multi-slot batch concurrency audit (B=1,2,4,8; 0 real weights)"]
fn synthetic_40l_qwen4_batch_concurrency_audit() {
    use model_qwen4::{Qwen4BatchCommitIn, Qwen4BatchDecodeIn, Qwen4BatchVerifyIn};

    println!("\n======================================================================");
    println!("QWEN4 40L MULTI-SLOT BATCH CONCURRENCY AUDIT — HRNAX-S1 + INT8 DFlash2");
    println!("======================================================================");
    let backend = Arc::new(metal().expect("Metal backend"));
    let model = build_synthetic_40l_qwen4(
        Arc::clone(&backend),
        SyntheticProfile::HrnaxS1,
        KvDtype::Q8,
        Elem::BF16,
        2048,
        2048,
    )
    .expect("build synthetic 40L S1");
    let drafter = build_synthetic_drafter(&model, dflash::DrafterWeightDtype::Int8);
    let target = model_qwen4::Qwen4DraftTarget::from_drafter_cfg(&model, &drafter.cfg);

    let max_b = 8usize;
    let mut states = Vec::with_capacity(max_b);
    let mut snaps = Vec::with_capacity(max_b);
    let mut rings = Vec::with_capacity(max_b);
    let mut taps = Vec::with_capacity(max_b);
    let mut bufs = Vec::with_capacity(max_b);

    let prompt_128: Vec<u32> = (0..128).map(|i| ((i * 97 + 13) % 248_000) as u32).collect();
    for b in 0..max_b {
        let mut st = model.new_state(2048).expect("new_state");
        let snap = model.alloc_recurrent_snapshot(&st).expect("alloc snap");
        let mut ring = drafter.new_ring().expect("new_ring");
        let mut tp = model_qwen4::Qwen4TapBufs::for_drafter(backend.as_ref(), &drafter.cfg, 256)
            .expect("taps");
        let p: Vec<u32> = prompt_128
            .iter()
            .map(|&x| (x + (b as u32) * 19) % 248_000)
            .collect();
        model
            .prefill_with_ring(&mut st, &p, true, &drafter, &mut ring, &mut tp)
            .expect("prefill_with_ring");
        states.push(st);
        snaps.push(snap);
        rings.push(ring);
        taps.push(tp);
        bufs.push(dflash::DraftBufs::alloc(backend.as_ref(), &drafter.cfg).expect("bufs"));
    }

    // 1. Plain multi-slot decode (`B = 1, 2, 4, 8`)
    println!("\n--- Plain multi-slot decode (`decode_steps_batch`) ---");
    for &b_cnt in &[1usize, 2, 4, 8] {
        // Warmup
        for w in 0..2u32 {
            let mut items: Vec<Qwen4BatchDecodeIn<'_, _>> = states[..b_cnt]
                .iter_mut()
                .enumerate()
                .map(|(i, st)| Qwen4BatchDecodeIn {
                    state: st,
                    token: 500 + w * 16 + i as u32,
                    taps: None,
                })
                .collect();
            model.decode_steps_batch(&mut items).expect("plain warmup");
        }
        let mut walls = Vec::new();
        for r in 0..9u32 {
            let t0 = Instant::now();
            let mut items: Vec<Qwen4BatchDecodeIn<'_, _>> = states[..b_cnt]
                .iter_mut()
                .enumerate()
                .map(|(i, st)| Qwen4BatchDecodeIn {
                    state: st,
                    token: 800 + r * 16 + i as u32,
                    taps: None,
                })
                .collect();
            model.decode_steps_batch(&mut items).expect("plain bench");
            walls.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let w = median(walls);
        let agg = (b_cnt as f64) * 1000.0 / w;
        println!(
            "  B={b_cnt} plain (M={b_cnt:2}): wall={w:6.2} ms/step | agg={agg:6.1} tok/s ({:5.1} tok/s/slot)",
            agg / (b_cnt as f64),
        );
    }

    // 2. Full async-pipelined DFlash2 multi-slot rounds (`B = 1, 2, 4, 8`)
    println!("\n--- Full async-pipelined DFlash2 multi-slot rounds (keep=4 -> 4.0 tok/rd) ---");
    for &b_cnt in &[1usize, 2, 4, 8] {
        // Reset each slot to clean pos=128
        for i in 0..b_cnt {
            model.reset_state(&mut states[i]).unwrap();
            rings[i].clear();
            let p: Vec<u32> = prompt_128
                .iter()
                .map(|&x| (x + (i as u32) * 19) % 248_000)
                .collect();
            model
                .prefill_with_ring(
                    &mut states[i],
                    &p,
                    true,
                    &drafter,
                    &mut rings[i],
                    &mut taps[i],
                )
                .unwrap();
        }

        let mut rd_walls = Vec::new();
        let mut d_walls = Vec::new();
        let mut v_walls = Vec::new();
        let mut pending: Option<<gpu_rt::MetalBackend as Backend>::Ticket> = None;
        for r in 0..9u32 {
            let pos0s: Vec<u32> = states[..b_cnt].iter().map(|s| s.pos()).collect();
            let roots: Vec<u32> = (0..b_cnt).map(|i| 1000 + r * 32 + i as u32).collect();
            let t_all = Instant::now();

            let t_d = Instant::now();
            let pair_items: Vec<dflash::PairDraftIn<'_, _>> = (0..b_cnt)
                .map(|i| dflash::PairDraftIn {
                    ring: &rings[i],
                    bufs: &bufs[i],
                    root: roots[i],
                    anchor: u64::from(pos0s[i]),
                    m: 7,
                    prev: if i == 0 { pending.take() } else { None },
                })
                .collect();
            let (lats, _, prev_res) = drafter
                .draft_lattices_batch_into_after(&target, pair_items)
                .expect("batch draft");
            for pr in prev_res {
                pr.expect("prev commit ok");
            }
            let d_ms = t_d.elapsed().as_secs_f64() * 1e3;

            let vts: Vec<Vec<u32>> = roots
                .iter()
                .zip(lats.iter())
                .map(|(&rt, lat)| {
                    let mut v = Vec::with_capacity(8);
                    v.push(rt);
                    v.extend_from_slice(&lat.best_chain().tokens);
                    v
                })
                .collect();

            let t_v = Instant::now();
            {
                let mut vitems: Vec<Qwen4BatchVerifyIn<'_, _>> = states[..b_cnt]
                    .iter_mut()
                    .zip(snaps[..b_cnt].iter_mut())
                    .zip(taps[..b_cnt].iter_mut())
                    .zip(vts.iter())
                    .map(|(((st, sn), tp), vt)| Qwen4BatchVerifyIn {
                        state: st,
                        snap: sn,
                        tokens: vt.as_slice(),
                        taps: Some(tp),
                    })
                    .collect();
                let _ = model
                    .verify_chains_batch_into(&mut vitems)
                    .expect("batch verify");
            }
            let v_ms = t_v.elapsed().as_secs_f64() * 1e3;

            {
                let mut citems: Vec<Qwen4BatchCommitIn<'_, _>> = states[..b_cnt]
                    .iter_mut()
                    .zip(snaps[..b_cnt].iter())
                    .zip(rings[..b_cnt].iter_mut())
                    .zip(taps[..b_cnt].iter())
                    .enumerate()
                    .map(|(i, (((st, sn), rg), tp))| Qwen4BatchCommitIn {
                        state: st,
                        snap: sn,
                        kv_pos_before: pos0s[i],
                        accepted_tokens: &vts[i][..4],
                        ring: Some((&drafter, rg, tp)),
                    })
                    .collect();
                pending = model
                    .commit_accepted_batch_async(&mut citems)
                    .expect("batch commit");
            }

            let tot_ms = t_all.elapsed().as_secs_f64() * 1e3;
            if r >= 2 {
                rd_walls.push(tot_ms);
                d_walls.push(d_ms);
                v_walls.push(v_ms);
            }
        }
        if let Some(t) = pending.take() {
            backend.wait(t).unwrap();
        }
        let rw = median(rd_walls);
        let dw = median(d_walls);
        let vw = median(v_walls);
        let agg_4 = (b_cnt as f64) * 4000.0 / rw;
        let agg_55 = (b_cnt as f64) * 5500.0 / rw;
        println!(
            "  B={b_cnt} DFlash2 (M={:2}): wall={rw:6.2} ms/rd (draft={dw:5.2}, ver={vw:5.2}) | @4.0t/rd={agg_4:6.1} tok/s ({:5.1}/slot) | @5.5t/rd={agg_55:6.1} tok/s",
            b_cnt * 8,
            agg_4 / (b_cnt as f64),
        );
    }
}
