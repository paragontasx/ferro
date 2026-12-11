//! Buffers, accounting, and residency sets.

#![cfg(target_os = "macos")]

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, GpuError, metal};
use half::{bf16, f16};

#[test]
fn bf16_f16_f32_round_trip() {
    let b = metal().unwrap();
    let vals: Vec<f32> = (0..1000).map(|i| (i as f32 - 500.0) * 0.37).collect();
    for elem in [Elem::F16, Elem::BF16, Elem::F32] {
        let bytes = host::encode_f32(elem, &vals);
        let buf = b.alloc(bytes.len() as u64, BufKind::Scratch).unwrap();
        b.write(&buf, 0, &bytes).unwrap();
        let mut back = vec![0u8; bytes.len()];
        b.read(&buf, 0, &mut back).unwrap();
        assert_eq!(back, bytes, "{elem:?} bytes");
        let got = host::decode_f32(elem, &back);
        for (g, v) in got.iter().zip(&vals) {
            let want = match elem {
                Elem::F16 => f16::from_f32(*v).to_f32(),
                Elem::BF16 => bf16::from_f32(*v).to_f32(),
                _ => *v,
            };
            assert_eq!(g.to_bits(), want.to_bits(), "{elem:?} {v}");
        }
    }
    // An offset write lands where it says and leaves the rest alone.
    let buf = b.alloc(16, BufKind::Scratch).unwrap();
    b.write(&buf, 6, &[1, 2, 3]).unwrap();
    let mut back = [0xAAu8; 16];
    b.read(&buf, 0, &mut back).unwrap();
    assert_eq!(back, [0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0]);
    assert!(matches!(
        b.write(&buf, 14, &[0; 3]),
        Err(GpuError::Buffer(_))
    ));
    let mut over = [0u8; 4];
    assert!(matches!(
        b.read(&buf, 13, &mut over),
        Err(GpuError::Buffer(_))
    ));
}

#[test]
fn memory_totals_follow_alloc_and_release() {
    let b = metal().unwrap();
    let m0 = b.memory();
    assert_eq!((m0.weights_bytes, m0.scratch_bytes, m0.buffers), (0, 0, 0));
    let w1 = b.alloc(3 << 20, BufKind::Weights).unwrap();
    let w2 = b.alloc(1000, BufKind::Weights).unwrap();
    let s1 = b.alloc(5 << 20, BufKind::Scratch).unwrap();
    let m = b.memory();
    assert_eq!(m.weights_bytes, (3 << 20) + 1000);
    assert_eq!(m.scratch_bytes, 5 << 20);
    assert_eq!(m.buffers, 3);
    assert!(m.device_allocated >= (8 << 20), "{m:?}");
    let w2b = w2.clone();
    drop(w2);
    assert_eq!(
        b.memory().weights_bytes,
        (3 << 20) + 1000,
        "a clone keeps it alive"
    );
    drop(w2b);
    assert_eq!(b.memory().weights_bytes, 3 << 20);
    assert_eq!(b.memory().buffers, 2);
    drop(s1);
    drop(w1);
    let m = b.memory();
    assert_eq!((m.weights_bytes, m.scratch_bytes, m.buffers), (0, 0, 0));
    let sets: u64 = b.residency_sets().iter().map(|s| s.2).sum();
    assert_eq!(sets, 0, "released buffers left their sets");
}

#[test]
fn alloc_past_limit_is_over_budget() {
    let b = metal().unwrap();
    b.set_limit(Some(10 << 20));
    let a = b.alloc(6 << 20, BufKind::Weights).unwrap();
    match b.alloc(5 << 20, BufKind::Scratch) {
        Err(GpuError::OverBudget { asked, used, limit }) => {
            assert_eq!((asked, used, limit), (5 << 20, 6 << 20, 10 << 20));
        }
        other => panic!("expected OverBudget, got {other:?}"),
    }
    assert_eq!(
        b.memory().scratch_bytes,
        0,
        "a refused alloc leaves no trace"
    );
    let c = b.alloc(4 << 20, BufKind::Scratch).unwrap();
    drop(a);
    let d = b.alloc(6 << 20, BufKind::Scratch).unwrap();
    assert_eq!(b.memory().limit, Some(10 << 20));
    b.set_limit(None);
    let e = b.alloc(64 << 20, BufKind::Scratch).unwrap();
    drop((c, d, e));
}

#[test]
fn weights_and_scratch_use_separate_sets() {
    let b = metal().unwrap();
    let w = b.alloc(1 << 20, BufKind::Weights).unwrap();
    let s = b.alloc(1 << 20, BufKind::Scratch).unwrap();
    assert_ne!(w.set(), s.set());
    let sets = b.residency_sets();
    assert_eq!(sets[w.set()].0, BufKind::Weights);
    assert_eq!(sets[s.set()].0, BufKind::Scratch);
    let w2 = b.alloc(1 << 20, BufKind::Weights).unwrap();
    assert_eq!(
        w2.set(),
        w.set(),
        "a second weight buffer shares the weights set"
    );
    assert!(b.memory().sets >= 2);
}

#[test]
fn buffer_over_the_cap_gets_a_set_of_its_own() {
    let b = metal().unwrap();
    // The Studio's real cap is 5% of its working set (several GB); lower it so a 600 MB buffer is over it.
    let real = b.set_residency_cap_for_test(512 << 20);
    assert!(real >= 64 << 20, "cap {real}");
    let small = b.alloc(1 << 20, BufKind::Weights).unwrap();
    let big = b.alloc(600 << 20, BufKind::Weights).unwrap();
    assert_ne!(big.set(), small.set());
    let sets = b.residency_sets();
    assert_eq!(
        sets[big.set()].1,
        600 << 20,
        "the set holds the big buffer alone"
    );
    assert_eq!(sets[big.set()].2, 1);
    let next = b.alloc(1 << 20, BufKind::Weights).unwrap();
    assert_eq!(
        next.set(),
        small.set(),
        "later small buffers go back to the shared set"
    );
}

#[test]
fn host_ptr_writes_are_seen_by_read() {
    let b = metal().unwrap();
    assert!(b.caps().unified_memory);
    let buf = b.alloc(64, BufKind::Scratch).unwrap();
    let p = b.host_ptr(&buf).expect("unified memory");
    // The test writes through the pointer the runtime hands out; that is the contract under test.
    let s = std::ptr::slice_from_raw_parts_mut(p.as_ptr(), 64);
    #[allow(unsafe_code)]
    // SAFETY: `p` points at the buffer's 64 host-visible bytes, alive while `buf` is; no GPU pass uses them.
    unsafe {
        for (i, v) in (*s).iter_mut().enumerate() {
            *v = i as u8 ^ 0x5A;
        }
    }
    let mut out = [0u8; 64];
    b.read(&buf, 0, &mut out).unwrap();
    for (i, v) in out.iter().enumerate() {
        assert_eq!(*v, i as u8 ^ 0x5A);
    }
}

#[test]
fn caps_name_the_device() {
    let b = metal().unwrap();
    let c = b.caps();
    assert!(!c.device_name.is_empty());
    assert!(c.recommended_working_set > 0);
    assert!(c.os_version.0 >= 14);
    assert_eq!(b.name(), "metal");
    b.keep_alive();
}

#[test]
fn zero_byte_buffers_are_allowed() {
    let b = metal().unwrap();
    let z = b.alloc(0, BufKind::Scratch).unwrap();
    assert_eq!(z.len(), 0);
    assert_eq!(b.memory().scratch_bytes, 0);
}

#[test]
fn read_f32_matches_decode_and_checks_bounds() {
    let b = metal().unwrap();
    let vals: Vec<f32> = vec![
        0.0,
        -0.0,
        1.0,
        -42.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(1),
        f32::from_bits(0x7FC0_1234), // quiet NaN payload
        std::f32::consts::PI,
        -1e30,
    ];
    let bytes = gpu_rt::elem::host::encode_f32(gpu_rt::Elem::F32, &vals);
    let buf = b.alloc(bytes.len() as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &bytes).unwrap();

    // Full read
    let mut got = vec![0.0f32; vals.len()];
    b.read_f32(&buf, 0, &mut got).unwrap();
    for (g, e) in got.iter().zip(&vals) {
        assert_eq!(g.to_bits(), e.to_bits());
    }

    // Offset slice read
    let mut sub = vec![0.0f32; 4];
    b.read_f32(&buf, 3 * 4, &mut sub).unwrap();
    for (g, e) in sub.iter().zip(&vals[3..7]) {
        assert_eq!(g.to_bits(), e.to_bits());
    }

    // Empty read at end succeeds
    let mut empty: Vec<f32> = Vec::new();
    b.read_f32(&buf, bytes.len() as u64, &mut empty).unwrap();

    // Out of bounds rejected
    let mut oob = vec![0.0f32; 2];
    assert!(
        b.read_f32(&buf, (vals.len() - 1) as u64 * 4, &mut oob)
            .is_err()
    );
}
