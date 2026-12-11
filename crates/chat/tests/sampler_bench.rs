use std::hint::black_box;
use std::time::Instant;

use chat::sampler::{Sampler, VocabTailStats};
use chat::types::Params;

fn make_realistic_logits(v: usize, seed: u64) -> Vec<f32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut logits = Vec::with_capacity(v);
    for _ in 0..v {
        // Rough Gaussian-like logits centered near -2.0 with std ~3.0
        let u1 = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        let u2 = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        let u3 = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        logits.push(-2.0 + (u1 + u2 + u3 - 1.5) * 6.0);
    }
    // Inject realistic top-20 peaked LLM logits at spread-out positions
    for j in 0..32usize {
        let idx = ((next_u64() as usize) % (v - 1000)) + 50;
        logits[idx] = 16.0 - (j as f32) * 0.45;
    }
    logits
}

fn make_peaked_llm_logits(v: usize, seed: u64) -> Vec<f32> {
    let mut x = seed ^ 0x517C_C1B7_2722_0A95;
    let mut next_u64 = || -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut logits = Vec::with_capacity(v);
    for _ in 0..v {
        let u1 = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        let u2 = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        let u3 = ((next_u64() >> 40) as f32) * (1.0 / ((1u64 << 24) as f32));
        logits.push((u1 + u2 + u3 - 1.5) * 4.0);
    }
    for j in 0..32usize {
        let idx = ((next_u64() as usize) % (v - 1000)) + 50;
        logits[idx] = 22.0 - (j as f32) * 0.45;
    }
    logits
}

fn qwen4_masked_ids() -> Vec<u32> {
    // Realistic 27 Qwen4 masked special IDs in 248044..=248076
    (248_044..=248_076)
        .filter(|&id| {
            !matches!(
                id,
                248_044 | 248_045 | 248_046 | 248_068 | 248_069 | 248_070
            )
        })
        .collect()
}

#[test]
#[ignore = "microbenchmark: run explicitly with cargo test --release -p chat --test sampler_bench -- --ignored --nocapture"]
fn bench_sampler_v248320_64rows() {
    const V: usize = 248_320;
    const ROWS: usize = 64;
    let rows: Vec<Vec<f32>> = (0..ROWS)
        .map(|r| make_realistic_logits(V, 1000 + r as u64))
        .collect();
    let masked = qwen4_masked_ids();
    let prior: Vec<u32> = (0..512).map(|i| (i * 97) % (V as u32)).collect();

    let cases: Vec<(&str, Params, Vec<u32>, &[u32])> = vec![
        (
            "choose top_k=20 T=1.0 top_p=0.95 (27 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                ..Params::default()
            },
            masked.clone(),
            &[],
        ),
        (
            "choose top_k=20 T=1.0 top_p=0.95 (0 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                ..Params::default()
            },
            vec![],
            &[],
        ),
        (
            "choose top_k=0  T=1.0 top_p=0.95 (27 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 0,
                ..Params::default()
            },
            masked.clone(),
            &[],
        ),
        (
            "choose top_k=40 T=1.0 top_p=0.95 (27 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 40,
                ..Params::default()
            },
            masked.clone(),
            &[],
        ),
        (
            "choose top_k=64 T=1.0 top_p=0.95 (27 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 64,
                ..Params::default()
            },
            masked.clone(),
            &[],
        ),
        (
            "choose top_k=20 T=1.0 top_p=0.95 rep=1.05 (512 prior)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                repetition_penalty: 1.05,
                ..Params::default()
            },
            masked.clone(),
            &prior,
        ),
    ];

    println!("\n=== CPU Sampler Benchmark (V={V}, 64 rows, M5 Max) ===");
    for (label, params, m, pr) in &cases {
        let sampler = Sampler::new(params.clone(), 42, V as u32, m.clone());
        // Warmup
        for (r, logits) in rows.iter().enumerate() {
            black_box(sampler.choose_from_logits(r as u64, pr, logits));
        }
        let iters = 5;
        let t0 = Instant::now();
        let mut acc = 0u64;
        for it in 0..iters {
            for (r, logits) in rows.iter().enumerate() {
                acc = acc.wrapping_add(u64::from(sampler.choose_from_logits(
                    (it * ROWS + r) as u64,
                    pr,
                    logits,
                )));
            }
        }
        let dt = t0.elapsed();
        black_box(acc);
        let ms_64 = dt.as_secs_f64() * 1000.0 / (iters as f64);
        let ms_26 = ms_64 * (26.0 / 64.0);
        let us_row = ms_64 * 1000.0 / (ROWS as f64);
        println!(
            "{label:52} | {us_row:7.1} us/row | {ms_26:6.2} ms/26rows | {ms_64:6.2} ms/64rows"
        );
    }

    // dist_from_logits benchmark
    let dist_cases: Vec<(&str, Params, Vec<u32>)> = vec![
        (
            "dist   top_k=20 T=1.0 top_p=0.95 (27 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 20,
                ..Params::default()
            },
            masked.clone(),
        ),
        (
            "dist   top_k=0  T=1.0 top_p=0.95 (27 masks)",
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: 0,
                ..Params::default()
            },
            masked.clone(),
        ),
    ];
    for (label, params, m) in &dist_cases {
        let sampler = Sampler::new(params.clone(), 42, V as u32, m.clone());
        for logits in &rows {
            black_box(sampler.dist_from_logits(&[], logits));
        }
        let iters = 5;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            for logits in &rows {
                acc += sampler.dist_from_logits(&[], logits).len();
            }
        }
        let dt = t0.elapsed();
        black_box(acc);
        let ms_64 = dt.as_secs_f64() * 1000.0 / (iters as f64);
        let ms_26 = ms_64 * (26.0 / 64.0);
        let us_row = ms_64 * 1000.0 / (ROWS as f64);
        println!(
            "{label:52} | {us_row:7.1} us/row | {ms_26:6.2} ms/26rows | {ms_64:6.2} ms/64rows"
        );
    }

    // GPU-topk fast path benchmark (64 pre-sorted pairs)
    let top64: Vec<(u32, f32)> = (0..64)
        .map(|j| ((j * 1000 + 7) as u32, 16.0 - (j as f32) * 0.25))
        .collect();
    let stats = VocabTailStats {
        max_logit: 16.0,
        sum_exp_t1: 5.0,
        sum_exp_t2: 10.0,
    };
    let sampler = Sampler::new(
        Params {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            ..Params::default()
        },
        42,
        V as u32,
        masked.clone(),
    );
    let iters = 1000;
    let t0 = Instant::now();
    let mut acc = 0u64;
    for it in 0..iters {
        for r in 0..ROWS {
            let id = sampler
                .try_choose_from_topk_with_stats((it * ROWS + r) as u64, &[], &top64, Some(stats))
                .expect("topk hit");
            acc = acc.wrapping_add(u64::from(id));
        }
    }
    let dt = t0.elapsed();
    black_box(acc);
    let ms_64 = dt.as_secs_f64() * 1000.0 / (iters as f64);
    let us_row = ms_64 * 1000.0 / (ROWS as f64);
    println!(
        "{:52} | {:7.3} us/row | {:6.4} ms/26rows | {:6.4} ms/64rows",
        "try_choose_from_topk (K=64 -> top_k=20)",
        us_row,
        ms_64 * (26.0 / 64.0),
        ms_64
    );

    // Peaked realistic LLM logits (max=22, bulk ~ N(0, 2.0)): verify top_k=0 binned fast path!
    let peaked: Vec<Vec<f32>> = (0..ROWS)
        .map(|r| make_peaked_llm_logits(V, 5000 + r as u64))
        .collect();
    for (label, tk) in [
        ("peaked choose top_k=20 T=1.0 top_p=0.95 (27 masks)", 20u32),
        ("peaked choose top_k=0  T=1.0 top_p=0.95 (27 masks)", 0u32),
        ("peaked dist   top_k=0  T=1.0 top_p=0.95 (27 masks)", 0u32),
    ] {
        let s = Sampler::new(
            Params {
                temperature: 1.0,
                top_p: 0.95,
                top_k: tk,
                ..Params::default()
            },
            42,
            V as u32,
            masked.clone(),
        );
        let is_dist = label.contains("dist");
        for (r, logits) in peaked.iter().enumerate() {
            if is_dist {
                black_box(s.dist_from_logits(&[], logits));
            } else {
                black_box(s.choose_from_logits(r as u64, &[], logits));
            }
        }
        let iters = 10;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for it in 0..iters {
            for (r, logits) in peaked.iter().enumerate() {
                if is_dist {
                    acc += s.dist_from_logits(&[], logits).len();
                } else {
                    acc += s.choose_from_logits((it * ROWS + r) as u64, &[], logits) as usize;
                }
            }
        }
        let dt = t0.elapsed();
        black_box(acc);
        let ms_64 = dt.as_secs_f64() * 1000.0 / (iters as f64);
        let ms_26 = ms_64 * (26.0 / 64.0);
        let us_row = ms_64 * 1000.0 / (ROWS as f64);
        println!(
            "{label:52} | {us_row:7.1} us/row | {ms_26:6.2} ms/26rows | {ms_64:6.2} ms/64rows"
        );
    }
}
