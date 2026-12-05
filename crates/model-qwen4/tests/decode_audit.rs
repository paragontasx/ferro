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

use gpu_rt::{Elem, metal};
use hrnax_ref::V6Layout;
use model_qwen4::bench_synth::{SyntheticProfile, build_synthetic_40l_qwen4, profile_40l_stages};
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
    audit_profile("HRNAX-Q1-Final (BF16 DN Shipped)", SyntheticProfile::HrnaxQ1Final);
    audit_profile("BF16 + Q7 Fusions", SyntheticProfile::Bf16);
}

#[test]
#[ignore = "per-subsystem Metal GPU stage profiler across M=1, M=8, M=2048 (0 real weights)"]
fn synthetic_40l_stage_profile() {
    for (label, profile) in [
        ("HRNAX-Q1-Final (BF16 DN Shipped)", SyntheticProfile::HrnaxQ1Final),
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
