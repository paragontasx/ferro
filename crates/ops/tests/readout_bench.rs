#![cfg(target_os = "macos")]

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, ScratchPool, View, metal};
use ops::Ops;
use ops::topk::TOPK_VOCAB_STATS_LEN;

#[test]
#[ignore = "microbenchmark: run explicitly with cargo test --release -p ops --test readout_bench -- --ignored --nocapture"]
fn bench_metal_readout_64x248320() {
    const ROWS: u32 = 64;
    const V: u32 = 248_320;
    const K: u32 = 64;

    let bk = Arc::new(metal().expect("metal"));
    let ops = Ops::new(Arc::clone(&bk), ScratchPool::default()).expect("ops");

    let n_elems = u64::from(ROWS) * u64::from(V);
    let logits_buf = bk
        .alloc(n_elems * 4, BufKind::Scratch)
        .expect("alloc logits");
    let logits = View::new(logits_buf, Elem::F32, n_elems);

    // Fill with non-zero realistic floats
    let mut row_f32 = vec![-2.0f32; V as usize];
    for j in 0..64usize {
        row_f32[j * 3000 + 17] = 16.0 - (j as f32) * 0.25;
    }
    let row_bytes = host::encode_f32(Elem::F32, &row_f32);
    for r in 0..ROWS {
        bk.write(&logits.buf, u64::from(r) * u64::from(V) * 4, &row_bytes)
            .expect("write row");
    }

    let argmax_buf = bk
        .alloc(u64::from(ROWS) * 4, BufKind::Scratch)
        .expect("alloc argmax");
    let argmax_v = View::new(argmax_buf, Elem::U32, u64::from(ROWS));
    let ids_buf = bk
        .alloc(u64::from(ROWS) * u64::from(K) * 4, BufKind::Scratch)
        .expect("alloc ids");
    let ids_v = View::new(ids_buf, Elem::U32, u64::from(ROWS) * u64::from(K));
    let vals_buf = bk
        .alloc(u64::from(ROWS) * u64::from(K) * 4, BufKind::Scratch)
        .expect("alloc vals");
    let vals_v = View::new(vals_buf, Elem::F32, u64::from(ROWS) * u64::from(K));
    let stats_buf = bk
        .alloc(
            u64::from(ROWS) * u64::from(TOPK_VOCAB_STATS_LEN) * 4,
            BufKind::Scratch,
        )
        .expect("alloc stats");
    let stats_v = View::new(
        stats_buf,
        Elem::F32,
        u64::from(ROWS) * u64::from(TOPK_VOCAB_STATS_LEN),
    );

    println!("\n=== Metal Readout Benchmark (ROWS={ROWS}, V={V}, K={K}) ===");

    // 1. Warmup + time Ops::argmax (64 rows)
    for _ in 0..3 {
        let mut b = bk.begin();
        ops.argmax(&mut b, &logits, ROWS, V, &argmax_v).unwrap();
        let t = bk.commit(b);
        bk.wait(t).unwrap();
    }
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut b = bk.begin();
        ops.argmax(&mut b, &logits, ROWS, V, &argmax_v).unwrap();
        let t = bk.commit(b);
        bk.wait(t).unwrap();
        let mut raw = vec![0u8; (ROWS as usize) * 4];
        bk.read(&argmax_v.buf, 0, &mut raw).unwrap();
        black_box(raw);
    }
    let ms_argmax = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("Ops::argmax (64x248320 + readback 256B)             : {ms_argmax:6.3} ms/round");

    // 2. Warmup + time Ops::topk_vocab_with_stats (64 rows, K=64)
    for _ in 0..3 {
        let mut b = bk.begin();
        ops.topk_vocab_with_stats(&mut b, &logits, ROWS, V, V, K, &ids_v, &vals_v, &stats_v)
            .unwrap();
        let t = bk.commit(b);
        bk.wait(t).unwrap();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        let mut b = bk.begin();
        ops.topk_vocab_with_stats(&mut b, &logits, ROWS, V, V, K, &ids_v, &vals_v, &stats_v)
            .unwrap();
        let t = bk.commit(b);
        bk.wait(t).unwrap();
        let mut raw_ids = vec![0u8; (ROWS as usize) * (K as usize) * 4];
        let mut raw_vals = vec![0u8; (ROWS as usize) * (K as usize) * 4];
        let mut raw_st = vec![0u8; (ROWS as usize) * (TOPK_VOCAB_STATS_LEN as usize) * 4];
        bk.read(&ids_v.buf, 0, &mut raw_ids).unwrap();
        bk.read(&vals_v.buf, 0, &mut raw_vals).unwrap();
        bk.read(&stats_v.buf, 0, &mut raw_st).unwrap();
        black_box((raw_ids, raw_vals, raw_st));
    }
    let ms_topk = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!("Ops::topk_vocab_with_stats (64x248320 + readback 33K): {ms_topk:6.3} ms/round");

    // 3. Time current logits_row_f32 (backend.read + host::decode_f32) for 26 rows and 64 rows
    for r in 0..ROWS {
        let mut raw = vec![0u8; (V as usize) * 4];
        bk.read(&logits.buf, u64::from(r) * u64::from(V) * 4, &mut raw)
            .unwrap();
        black_box(host::decode_f32(Elem::F32, &raw));
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        for r in 0..ROWS {
            let mut raw = vec![0u8; (V as usize) * 4];
            bk.read(&logits.buf, u64::from(r) * u64::from(V) * 4, &mut raw)
                .unwrap();
            black_box(host::decode_f32(Elem::F32, &raw));
        }
    }
    let ms_read64 = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let ms_read26 = ms_read64 * (26.0 / 64.0);
    println!(
        "OLD logits_row_f32 (read+decode): {:6.1} us/row | {:6.2} ms/26rows | {:6.2} ms/64rows",
        ms_read64 * 1000.0 / (ROWS as f64),
        ms_read26,
        ms_read64
    );

    // 4. Time NEW Backend::read_f32 into reused Vec<f32> (zero per-row alloc, single copy)
    let mut reused = vec![0.0f32; V as usize];
    for r in 0..ROWS {
        bk.read_f32(&logits.buf, u64::from(r) * u64::from(V) * 4, &mut reused)
            .unwrap();
        black_box(&reused);
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        for r in 0..ROWS {
            bk.read_f32(&logits.buf, u64::from(r) * u64::from(V) * 4, &mut reused)
                .unwrap();
            black_box(&reused);
        }
    }
    let ms_new64 = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    let ms_new26 = ms_new64 * (26.0 / 64.0);
    println!(
        "NEW read_f32 (reused scratch)   : {:6.1} us/row | {:6.2} ms/26rows | {:6.2} ms/64rows",
        ms_new64 * 1000.0 / (ROWS as f64),
        ms_new26,
        ms_new64
    );
}
