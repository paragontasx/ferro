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
