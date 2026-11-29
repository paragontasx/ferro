//! Scratch pool tests: clones share one free list and one set of counters.

#![cfg(target_os = "macos")]

use gpu_rt::{Backend, Elem, ScratchPool, metal};

#[test]
fn scratch_pool_is_shared_by_clones() {
    let b = metal().unwrap();
    let pool: ScratchPool<_> = ScratchPool::default();
    let other = pool.clone();
    {
        let mut batch = b.begin();
        let v = pool.view(&b, &mut batch, Elem::F32, 1000).unwrap();
        assert_eq!((v.elem, v.len), (Elem::F32, 1000));
        b.wait(b.commit(batch)).unwrap();
    }
    // The buffer the first lease returned is reused through the clone, and both see the same counters.
    let mut batch = b.begin();
    let _w = other.view(&b, &mut batch, Elem::BF16, 2000).unwrap();
    b.wait(b.commit(batch)).unwrap();
    let (s1, s2) = (pool.stats(), other.stats());
    assert_eq!(s1, s2);
    assert_eq!((s1.allocated, s1.reused), (1, 1));
    assert_eq!(s1.allocated_bytes, 4096);
}

#[test]
fn fine_does_not_cannibalize_large_buffers() {
    let b = metal().unwrap();
    let pool = ScratchPool::fine();
    let large_len = 16u64 << 20;
    {
        let mut batch = b.begin();
        let _ = pool.view(&b, &mut batch, Elem::U8, large_len).unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    {
        let mut batch = b.begin();
        let _ = pool.view(&b, &mut batch, Elem::U8, 4096).unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    assert_eq!(pool.stats().allocated, 2);
    {
        let mut batch = b.begin();
        let _ = pool.view(&b, &mut batch, Elem::U8, large_len).unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    let st = pool.stats();
    assert_eq!((st.allocated, st.reused), (2, 1));
}

#[test]
fn fine_capped_evicts_stale_classes() {
    let b = metal().unwrap();
    let cap = 12u64 << 20;
    let pool = ScratchPool::fine_capped(cap);
    for i in 0..20u64 {
        let bytes = (256u64 << 10) + i * (400u64 << 10);
        let mut batch = b.begin();
        let _ = pool.view(&b, &mut batch, Elem::U8, bytes).unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    assert!(
        pool.live_bytes() <= cap,
        "live_bytes {} exceeds cap {}",
        pool.live_bytes(),
        cap
    );
    let mem = b.memory();
    assert!(
        mem.scratch_bytes <= cap,
        "device scratch_bytes {} exceeds cap {}",
        mem.scratch_bytes,
        cap
    );
}

#[test]
fn over_budget_drains_free_list_and_recovers() {
    let b = metal().unwrap();
    let limit = 16u64 << 20;
    b.set_limit(Some(limit));
    let pool = ScratchPool::fine();
    {
        let mut batch = b.begin();
        let _ = pool.view(&b, &mut batch, Elem::U8, 8u64 << 20).unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    assert_eq!(pool.free_bytes(), 8u64 << 20);
    {
        let mut batch = b.begin();
        let v = pool.view(&b, &mut batch, Elem::U8, 10u64 << 20).unwrap();
        assert_eq!(v.len, 10u64 << 20);
        b.wait(b.commit(batch)).unwrap();
    }
    assert!(b.memory().scratch_bytes <= limit);
}
