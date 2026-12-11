#![cfg(target_os = "macos")]
//! 0-ULP byte-exact parity tests for [`GpuDrafter::append_batch`] (`BL5-T2`):
//! - `C = 1, 2, 4, 8, 16` concurrent rings with heterogeneous `keep_i ∈ {0, 1, 3, 7, 8}`
//! - Mixed pre-existing ring states (empty, partial, near-wrap, gap reset, large positions)
//! - Ring wrap-around across physical row 0 and `n > ring.cap` overflow (pure and mixed with small items)
//! - Both `DrafterWeightDtype::Bf16` and `DrafterWeightDtype::Int8`, across both non-128-multiple
//!   and 128-multiple `in_features` (`fc`, `k`, `v`)
//! - Up-front validation without mutating any ring on error.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use dflash::config::{Pin, admit_config};
use dflash::forward::DrafterWeightDtype;
use dflash::kernels::Kit;
use dflash::testkit::TinyTarget;
use dflash::testkit::tiny::{
    TINY_PIN, config_json, inkling_like_facts, random_tensors, raw_uncapped_facts, tiny_config,
};
use dflash::{BatchRingAppend, DeviceWeights, GpuDrafter, GpuRing, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use ops::Ops;

type B = MetalBackend;
type V = View<B>;

fn backend() -> Arc<B> {
    static B_INST: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    B_INST
        .get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

fn kit() -> Kit<B> {
    static K_INST: OnceLock<Kit<MetalBackend>> = OnceLock::new();
    K_INST
        .get_or_init(|| {
            Kit::new(Arc::new(
                Ops::new(backend(), ScratchPool::default()).expect("ops"),
            ))
        })
        .clone()
}

fn run<T>(f: impl FnOnce(&mut MetalBatch) -> T) -> T {
    let b = backend();
    let mut batch = b.begin();
    let out = f(&mut batch);
    b.wait(b.commit(batch)).expect("batch ran");
    out
}

fn upload_f32(elem: Elem, vals: &[f32]) -> V {
    let bytes = host::encode_f32(elem, vals);
    let b = backend();
    let buf = b
        .alloc((bytes.len() as u64).max(4), BufKind::Scratch)
        .unwrap();
    if !bytes.is_empty() {
        b.write(&buf, 0, &bytes).unwrap();
    }
    View::new(buf, elem, vals.len() as u64)
}

fn read_bytes(v: &V) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    out
}

fn assert_rings_byte_exact(got: &GpuRing<B>, want: &GpuRing<B>, layers: usize, ctx: &str) {
    assert_eq!(
        (got.base(), got.len(), got.end(), got.cap()),
        (want.base(), want.len(), want.end(), want.cap()),
        "{ctx}: ring metadata mismatch"
    );
    for li in 0..layers {
        assert_eq!(
            read_bytes(&got.k(li)),
            read_bytes(&want.k(li)),
            "{ctx}: layer {li} ring.k bytes differ (must be 0-ULP)"
        );
        assert_eq!(
            read_bytes(&got.v(li)),
            read_bytes(&want.v(li)),
            "{ctx}: layer {li} ring.v bytes differ (must be 0-ULP)"
        );
    }
}

fn make_drafter_with_pin(
    pin: &Pin,
    facts: &TargetFacts,
    seed: u64,
    dtype: DrafterWeightDtype,
) -> (TinyTarget, GpuDrafter<B>) {
    let cfg_bytes = serde_json::to_vec(&config_json(pin, facts)).unwrap();
    let cfg = admit_config(&cfg_bytes, pin, facts).expect("admit drafter");
    let target = TinyTarget::new(facts.clone(), seed);
    let tensors = random_tensors(&cfg, seed);
    let w = DeviceWeights::upload_with_dtype(backend().as_ref(), &cfg, dtype, |name| {
        let bits = &tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
            .2;
        Cow::Owned(host::u16_bytes(bits))
    })
    .unwrap();
    let gd = GpuDrafter::new(kit(), cfg, w);
    (target, gd)
}

fn make_drafter(
    facts: &TargetFacts,
    seed: u64,
    dtype: DrafterWeightDtype,
) -> (TinyTarget, GpuDrafter<B>) {
    let cfg = tiny_config(facts);
    let target = TinyTarget::new(facts.clone(), seed);
    let tensors = random_tensors(&cfg, seed);
    let w = DeviceWeights::upload_with_dtype(backend().as_ref(), &cfg, dtype, |name| {
        let bits = &tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
            .2;
        Cow::Owned(host::u16_bytes(bits))
    })
    .unwrap();
    let gd = GpuDrafter::new(kit(), cfg, w);
    (target, gd)
}

fn make_taps(target: &TinyTarget, n: usize, seed_base: u64) -> V {
    let mut vals = Vec::with_capacity(n * target.facts.tap_ids.len() * target.facts.tap_width);
    for r in 0..n as u64 {
        vals.extend(target.taps(seed_base + r));
    }
    upload_f32(Elem::BF16, &vals)
}

/// 128-wide hidden + 2 taps (`tap_row = 256`, `hidden = 128`) so `fc`, `l.k`, and `l.v` ALL have
/// `in_features % 128 == 0` (exercising the BF16 small-row vs large-row boundary on every matmul).
fn wide128_facts() -> TargetFacts {
    TargetFacts {
        tap_ids: vec![1, 4],
        tap_width: 128,
        hidden: 128,
        vocab_rows: 160,
        valid_vocab: 160,
        mask_id: 158,
        softcap: None,
        embedding: dflash::Embedding::Raw,
    }
}

#[test]
fn append_batch_matches_sequential_zero_ulp_bf16_and_int8() {
    let targets: Vec<(&str, TargetFacts)> = vec![
        ("inkling-256tap", inkling_like_facts()),
        ("raw-320tap", raw_uncapped_facts()),
        ("wide128-all128", wide128_facts()),
    ];

    for dtype in [DrafterWeightDtype::Bf16, DrafterWeightDtype::Int8] {
        for (tname, facts) in &targets {
            let (target, gd) = make_drafter(facts, 0xA99E_2026, dtype);
            let layers = gd.cfg.num_layers;

            // Cases covering C = 1, 2, 4, 8, 16 with heterogeneous keep_i ∈ {0, 1, 3, 7, 8},
            // including all-zero and single-active batches.
            let cases: Vec<(&str, Vec<usize>)> = vec![
                ("c1-k0", vec![0]),
                ("c1-k7", vec![7]),
                ("c2-all0", vec![0, 0]),
                ("c2-one-active", vec![0, 3]),
                ("c2-hetero", vec![1, 8]),
                ("c4-hetero", vec![0, 1, 7, 8]),
                ("c4-all3", vec![3, 3, 3, 3]),
                ("c8-hetero", vec![8, 0, 3, 7, 1, 8, 3, 7]),
                (
                    "c16-hetero",
                    vec![8, 7, 3, 1, 0, 8, 7, 3, 1, 8, 0, 7, 3, 8, 1, 7],
                ),
            ];

            for (cname, keeps) in cases {
                let c = keeps.len();
                let mut rings_batch: Vec<GpuRing<B>> =
                    (0..c).map(|_| gd.new_ring().unwrap()).collect();
                let mut rings_seq: Vec<GpuRing<B>> =
                    (0..c).map(|_| gd.new_ring().unwrap()).collect();

                // Pre-populate each slot with mixed initial states (empty, partial, high pos,
                // discontinuous anchor jump) identically on both `rings_batch` and `rings_seq`.
                let mut append_pos = Vec::with_capacity(c);
                for s in 0..c {
                    let (pre_n, pre_pos, gap) = match s % 4 {
                        0 => (0usize, 0u64, 0u64),
                        1 => (5usize, 13u64 + s as u64, 0u64),
                        2 => (9usize, 70_000u64 + s as u64 * 17, 0u64),
                        _ => (4usize, 500u64 + s as u64 * 11, 6u64), // discontinuous reset
                    };
                    if pre_n > 0 {
                        let pre_taps = make_taps(&target, pre_n, 1000 * s as u64 + 1);
                        run(|b| {
                            gd.append(b, &mut rings_batch[s], &pre_taps, pre_n, pre_pos)
                                .unwrap();
                            gd.append(b, &mut rings_seq[s], &pre_taps, pre_n, pre_pos)
                                .unwrap();
                        });
                        append_pos.push(pre_pos + pre_n as u64 + gap);
                    } else {
                        append_pos.push(s as u64 * 19);
                    }
                }

                let tap_views: Vec<V> = (0..c)
                    .map(|s| make_taps(&target, keeps[s], 50_000 + s as u64 * 1000))
                    .collect();

                run(|b| {
                    let mut items: Vec<BatchRingAppend<'_, B>> = rings_batch
                        .iter_mut()
                        .enumerate()
                        .map(|(s, ring)| BatchRingAppend {
                            ring,
                            taps: &tap_views[s],
                            n: keeps[s],
                            pos: append_pos[s],
                        })
                        .collect();
                    gd.append_batch(b, &mut items).unwrap();

                    for s in 0..c {
                        gd.append(b, &mut rings_seq[s], &tap_views[s], keeps[s], append_pos[s])
                            .unwrap();
                    }
                });

                for s in 0..c {
                    assert_rings_byte_exact(
                        &rings_batch[s],
                        &rings_seq[s],
                        layers,
                        &format!("{dtype:?} {tname} {cname} slot={s} keep={}", keeps[s]),
                    );
                }
            }
        }
    }
}

#[test]
fn append_batch_wrap_around_and_overflow_zero_ulp() {
    // Small sliding windows (`cap = 16` and `cap = 32`) so wrap-around and `n > ring.cap` overflow
    // run fast while also mixing `keep_i <= 16` and `keep_i > 16` in the same batch.
    for sliding_window in [17usize, 33usize] {
        let mut pin = TINY_PIN;
        pin.sliding_window = sliding_window;

        for dtype in [DrafterWeightDtype::Bf16, DrafterWeightDtype::Int8] {
            for facts in [inkling_like_facts(), wide128_facts()] {
                let (target, gd) = make_drafter_with_pin(&pin, &facts, 0x0AEF_1000, dtype);
                let cap = gd.cfg.ring_rows();
                assert_eq!(cap, sliding_window - 1);
                let layers = gd.cfg.num_layers;

                // 6 slots covering:
                // 0: keep = 0
                // 1: wrap-around mid-append (pre-filled near cap, append crosses physical row 0)
                // 2: small append (keep = 3 <= 16)
                // 3: exact cap append (n = cap)
                // 4: overflow append (n = cap + 9 > cap)
                // 5: heavy overflow append (n = 2 * cap + 5 > cap) on already-wrapped ring
                let specs: [(usize, u64, usize); 6] = [
                    (5, 10, 0),
                    (cap - 3, 100, 7),
                    (4, 200, 3),
                    (0, 300, cap),
                    (6, 400, cap + 9),
                    (cap, 500, 2 * cap + 5),
                ];

                let c = specs.len();
                let mut rings_batch: Vec<GpuRing<B>> =
                    (0..c).map(|_| gd.new_ring().unwrap()).collect();
                let mut rings_seq: Vec<GpuRing<B>> =
                    (0..c).map(|_| gd.new_ring().unwrap()).collect();
                let mut append_pos = Vec::with_capacity(c);

                for (s, &(pre_n, p0, _)) in specs.iter().enumerate() {
                    if pre_n > 0 {
                        let pre_taps = make_taps(&target, pre_n, 10_000 + s as u64 * 500);
                        run(|b| {
                            gd.append(b, &mut rings_batch[s], &pre_taps, pre_n, p0)
                                .unwrap();
                            gd.append(b, &mut rings_seq[s], &pre_taps, pre_n, p0)
                                .unwrap();
                        });
                    }
                    append_pos.push(p0 + pre_n as u64);
                }

                let tap_views: Vec<V> = specs
                    .iter()
                    .enumerate()
                    .map(|(s, &(_, _, n))| make_taps(&target, n, 90_000 + s as u64 * 1000))
                    .collect();

                run(|b| {
                    let mut items: Vec<BatchRingAppend<'_, B>> = rings_batch
                        .iter_mut()
                        .enumerate()
                        .map(|(s, ring)| BatchRingAppend {
                            ring,
                            taps: &tap_views[s],
                            n: specs[s].2,
                            pos: append_pos[s],
                        })
                        .collect();
                    gd.append_batch(b, &mut items).unwrap();

                    for (s, &(_, _, n)) in specs.iter().enumerate() {
                        gd.append(b, &mut rings_seq[s], &tap_views[s], n, append_pos[s])
                            .unwrap();
                    }
                });

                for (s, &(_, _, n)) in specs.iter().enumerate() {
                    assert_rings_byte_exact(
                        &rings_batch[s],
                        &rings_seq[s],
                        layers,
                        &format!("cap={cap} {dtype:?} h={} slot={s} n={n}", facts.hidden),
                    );
                }
            }
        }
    }
}

#[test]
fn append_batch_validates_all_items_up_front() {
    let (target, gd) = make_drafter(&inkling_like_facts(), 42, DrafterWeightDtype::Int8);
    let mut r0 = gd.new_ring().unwrap();
    let mut r1 = gd.new_ring().unwrap();
    let ok_taps = make_taps(&target, 2, 1);
    let wrong_len = make_taps(&target, 1, 2);
    let wrong_elem = upload_f32(Elem::F32, &vec![0.0f32; 2 * gd.cfg.tap_row()]);

    // Empty slice is a no-op.
    run(|b| {
        let mut empty: Vec<BatchRingAppend<'_, B>> = Vec::new();
        gd.append_batch(b, &mut empty).unwrap();
    });

    // Wrong length on item 1 must fail without advancing item 0.
    {
        let b = backend();
        let mut batch = b.begin();
        let mut items = [
            BatchRingAppend {
                ring: &mut r0,
                taps: &ok_taps,
                n: 2,
                pos: 0,
            },
            BatchRingAppend {
                ring: &mut r1,
                taps: &wrong_len,
                n: 2,
                pos: 0,
            },
        ];
        assert!(gd.append_batch(&mut batch, &mut items).is_err());
        assert!(r0.is_empty() && r1.is_empty());
    }

    // Wrong elem on item 1 must fail without advancing item 0.
    {
        let b = backend();
        let mut batch = b.begin();
        let mut items = [
            BatchRingAppend {
                ring: &mut r0,
                taps: &ok_taps,
                n: 2,
                pos: 0,
            },
            BatchRingAppend {
                ring: &mut r1,
                taps: &wrong_elem,
                n: 2,
                pos: 0,
            },
        ];
        assert!(gd.append_batch(&mut batch, &mut items).is_err());
        assert!(r0.is_empty() && r1.is_empty());
    }
}
