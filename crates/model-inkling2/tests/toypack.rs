//! The toy `hrnax-v1` pack and memory bill: admission, bill arithmetic, exact device weights parity,
//! and deterministic seeding.

use std::sync::Arc;

use gpu_rt::{Backend, ScratchPool, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::Cx;
use model_inkling2::bill::{self, Params};
use model_inkling2::toypack::{toy_config, toy_hrnax_config_json, write_toy_hrnax_pack};
use model_inkling2::{HrnaxPackSource, Input, Logits, Model, ModelOpts, TextConfig};
use ops::Ops;

fn text_cfg() -> TextConfig {
    let v: serde_json::Value = serde_json::from_str(&toy_hrnax_config_json(&[])).unwrap();
    TextConfig::from_json(&v["text_config"]).unwrap()
}

fn params(ctx: u64, slots: u64) -> Params {
    Params {
        ctx,
        slots,
        kv_bits: 16,
        act_f32: false,
        vision: true,
        drafter: None,
        prefill_chunk: 2048,
    }
}

#[test]
fn toy_pack_admits_and_bills() {
    let dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(dir.path(), 7, &[3]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    assert_eq!(pack.summary().t8_expert_banks, 1);
    assert_eq!(pack.summary().t4_expert_banks, 3);
    let cfg = toy_config();
    let b = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &params(4096, 2)).unwrap();
    let sum: u64 = b.terms.iter().map(|t| t.bytes).sum();
    assert_eq!(b.total(), sum);
    for name in [
        "weights.text",
        "weights.vision",
        "kv.full",
        "kv.rings",
        "kv.tails",
        "checkpoints",
        "scratch.text",
        "scratch.vision",
        "safety",
    ] {
        assert!(b.term(name).is_some_and(|t| t.bytes > 0), "{name}");
    }
    let one = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &params(4096, 1)).unwrap();
    let state = |b: &bill::Bill| b.sum_of("kv.");
    assert_eq!(state(&b), 2 * state(&one));
    let spec = model_inkling2::state::store_spec(&text_cfg(), 4096, gpu_rt::Elem::BF16).unwrap();
    assert_eq!(state(&one), spec.bytes());
    assert_eq!(
        b.term("checkpoints").unwrap().bytes,
        2 * bill::CKPT_KEEP_COMPACT * model_inkling2::ckpt::bytes(&spec)
    );
    let mut p8k = params(8_192, 2);
    p8k.drafter = Some(bill::DrafterFacts {
        weight_bytes: 1 << 20,
        tensors: 8,
        ring_bytes: 41_922_560,
    });
    let b8k = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &p8k).unwrap();
    let spec_8k =
        model_inkling2::state::store_spec(&text_cfg(), 8_192, gpu_rt::Elem::BF16).unwrap();
    assert_eq!(
        b8k.term("checkpoints").unwrap().bytes,
        2 * bill::CKPT_KEEP_COMPACT * (model_inkling2::ckpt::bytes(&spec_8k) + 41_922_560)
    );
    let mut pd = params(32_768, 2);
    pd.drafter = Some(bill::DrafterFacts {
        weight_bytes: 1 << 20,
        tensors: 8,
        ring_bytes: 41_922_560,
    });
    let bd = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &pd).unwrap();
    let spec_big =
        model_inkling2::state::store_spec(&text_cfg(), 32_768, gpu_rt::Elem::BF16).unwrap();
    assert_eq!(
        bd.term("checkpoints").unwrap().bytes,
        2 * bill::CKPT_KEEP_COMPACT * (model_inkling2::ckpt::bytes(&spec_big) + 41_922_560)
    );
    assert_eq!(bd.total(), bd.terms.iter().map(|t| t.bytes).sum::<u64>());
    assert!(bill::bill_hrnax(&cfg, &text_cfg(), &pack, &params(4096, 0)).is_err());
    let w = b.term("weights.text").unwrap();
    assert!(w.bytes >= w.exact && w.bytes - w.exact < w.buffers * bill::ROUND);
    let mut p8 = params(4096, 1);
    p8.kv_bits = 8;
    let b8 = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &p8).unwrap();
    let spec_q8 = model_inkling2::state::store_spec(&text_cfg(), 4096, gpu_rt::Elem::U8).unwrap();
    assert_eq!(state(&b8), spec_q8.bytes());
    assert_eq!(
        b8.term("checkpoints").unwrap().bytes,
        bill::CKPT_KEEP_COMPACT * model_inkling2::ckpt::bytes(&spec_q8)
    );
    let mut p32 = params(4096, 1);
    p32.kv_bits = 32;
    let b32 = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &p32).unwrap();
    let spec_f32 = model_inkling2::state::store_spec(&text_cfg(), 4096, gpu_rt::Elem::F32).unwrap();
    assert_eq!(state(&b32), spec_f32.bytes());
    assert_eq!(
        b32.term("checkpoints").unwrap().bytes,
        bill::CKPT_KEEP * model_inkling2::ckpt::bytes(&spec_f32)
    );
    let mut p4 = params(4096, 1);
    p4.kv_bits = 4;
    assert!(bill::bill_hrnax(&cfg, &text_cfg(), &pack, &p4).is_err());
}

#[test]
fn toy_pack_is_seeded() {
    let (a, b, c) = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    write_toy_hrnax_pack(a.path(), 3, &[]).unwrap();
    write_toy_hrnax_pack(b.path(), 3, &[]).unwrap();
    write_toy_hrnax_pack(c.path(), 4, &[]).unwrap();
    let read =
        |d: &std::path::Path| std::fs::read(d.join("model-00002-of-00002.safetensors")).unwrap();
    assert_eq!(read(a.path()), read(b.path()));
    assert_ne!(read(a.path()), read(c.path()));
}

#[test]
fn bill_weights_equal_the_device_after_load() {
    let dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(dir.path(), 11, &[3]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let cfg = toy_config();
    let b = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &params(256, 1)).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let bk = Arc::new(metal().unwrap());
    let pool = ScratchPool::default();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&bk), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&bk), pool).unwrap());
    let cx = Cx::new(ops).with_hrnax(hrnax);
    let before = bk.memory();
    let m = Model::load(text_cfg(), &src, cx, ModelOpts::default()).unwrap();
    let after = bk.memory();
    let w = b.term("weights.text").unwrap();
    assert_eq!(after.weights_bytes - before.weights_bytes, w.exact);
    assert_eq!(after.buffers - before.buffers, w.buffers);
    let mut slot = m.new_slot(256).unwrap();
    let ids = [200_000u32, 5, 9, 200_010, 200_001];
    let v = m
        .prefill(&mut slot, &Input::text(&ids), Logits::Last, None)
        .unwrap()
        .unwrap();
    let row = m.read(&v).unwrap();
    assert_eq!(row.len(), 200_058);
    assert!(row.iter().all(|x| x.is_finite()));
    let v = m.decode(&mut slot, &[17]).unwrap();
    assert!(m.read(&v).unwrap().iter().all(|x| x.is_finite()));
}

#[test]
fn bill_vision_weights_equal_the_device_after_load() {
    let dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(dir.path(), 12, &[]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let cfg = toy_config();
    let b = bill::bill_hrnax(&cfg, &text_cfg(), &pack, &params(256, 1)).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let bk = Arc::new(metal().unwrap());
    let up = model_common::Uploader::new(Arc::clone(&bk));
    let before = bk.memory();
    let _tower = model_inkling2::vision::VisionTower::load(&cfg.vision, &src, &up, &bk).unwrap();
    let after = bk.memory();
    let wv = b.term("weights.vision").unwrap();
    assert_eq!(after.weights_bytes - before.weights_bytes, wv.exact);
    assert_eq!(after.buffers - before.buffers, wv.buffers);
}

#[test]
fn bill_q8_state_and_checkpoints_equal_device_alloc() {
    let dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(dir.path(), 13, &[3]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let cfg = toy_config();
    let tc = text_cfg();
    let mut p8 = params(512, 1);
    p8.kv_bits = 8;
    p8.vision = false;
    let b8 = bill::bill_hrnax(&cfg, &tc, &pack, &p8).unwrap();
    let bk = Arc::new(metal().unwrap());
    let spec = model_inkling2::state::store_spec(&tc, 512, gpu_rt::Elem::U8).unwrap();

    let before_store = bk.memory();
    let store = model_inkling2::store::Store::new(&*bk, spec.clone()).unwrap();
    let after_store = bk.memory();
    let store_bufs = b8.term("kv.full").unwrap().buffers
        + b8.term("kv.rings").unwrap().buffers
        + b8.term("kv.tails").unwrap().buffers;
    assert_eq!(
        after_store.scratch_bytes - before_store.scratch_bytes,
        b8.sum_of("kv.")
    );
    assert_eq!(after_store.buffers - before_store.buffers, store_bufs);

    let ckpts = model_inkling2::ckpt::Ckpts::new(
        &*bk,
        &store,
        model_inkling2::ckpt::Policy::for_kv(gpu_rt::Elem::U8),
    )
    .unwrap();
    let after_ckpt = bk.memory();
    assert_eq!(ckpts.policy().keep as u64, bill::CKPT_KEEP_COMPACT);
    assert_eq!(
        after_ckpt.scratch_bytes - after_store.scratch_bytes,
        b8.term("checkpoints").unwrap().bytes
    );
    assert_eq!(
        after_ckpt.buffers - after_store.buffers,
        b8.term("checkpoints").unwrap().buffers
    );

    // F32 KV keeps `bill::CKPT_KEEP` (6) checkpoints and matches device alloc byte-for-byte.
    let mut p32 = params(512, 1);
    p32.kv_bits = 32;
    p32.vision = false;
    let b32 = bill::bill_hrnax(&cfg, &tc, &pack, &p32).unwrap();
    let spec32 = model_inkling2::state::store_spec(&tc, 512, gpu_rt::Elem::F32).unwrap();
    let m0_32 = bk.memory();
    let store32 = model_inkling2::store::Store::new(&*bk, spec32).unwrap();
    let m1_32 = bk.memory();
    assert_eq!(m1_32.scratch_bytes - m0_32.scratch_bytes, b32.sum_of("kv."));
    let ckpts32 = model_inkling2::ckpt::Ckpts::new(
        &*bk,
        &store32,
        model_inkling2::ckpt::Policy::for_kv(gpu_rt::Elem::F32),
    )
    .unwrap();
    let m2_32 = bk.memory();
    assert_eq!(ckpts32.policy().keep as u64, bill::CKPT_KEEP);
    assert_eq!(
        m2_32.scratch_bytes - m1_32.scratch_bytes,
        b32.term("checkpoints").unwrap().bytes
    );
    assert_eq!(
        m2_32.buffers - m1_32.buffers,
        b32.term("checkpoints").unwrap().buffers
    );
}
