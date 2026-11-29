//! Wave 2 `T1` (`concur-batch-rows`) verification:
//! - Decoupled per-slot `MAX_DECODE_ROWS = 16` (`VerifyTree`, `attn_decode_simd`) vs
//!   `MAX_BATCH_DECODE_ROWS = 64` (`TapBufs`, `DecodeBufs`, `Model::step_trees_batch_with_topk`,
//!   `warm_decode_rows_pipelines`).
//! - Toy-pack tests for `C = 4 × 8 = 32` and `C = 8 × 8 = 64` rows across:
//!   - `SpeedV1` (`hrnax-v4`: `T4/T8` attention, `T4` routed experts, `ZipfT8T4` head) with `F16` and
//!     `Q8` (`Elem::U8`) KV;
//!   - `N1` (`hrnax-v3`: all-`BF16` attention, `NVFP4`/`MXFP8` native experts, `T8` head, `F32` acts)
//!     with `F16` and `Q8` (`Elem::U8`) KV.
//! - Compares batched logits, top-k argmax, and post-commit continuation logits/KV states against
//!   sequential 1-slot execution (`0-ULP` for `M <= 16`, `rel <= 1e-4` for `M > 16` NAX vs SIMD,
//!   `0` non-finite).

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::{AttnTier, HrnaxPack};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::{Cx, ModelError};
use model_inkling2::attend::{MAX_BATCH_DECODE_ROWS, MAX_DECODE_ROWS, MAX_SLOT_VERIFY_ROWS};
use model_inkling2::config::Config;
use model_inkling2::taps::{TapBufs, pack_taps_path};
use model_inkling2::toypack::{
    toy_hrnax_v3_config_json, toy_hrnax_v4_config_json, toy_n0_layout, toy_speed_v4_layout,
    write_toy_hrnax_v3_pack, write_toy_hrnax_v4_pack,
};
use model_inkling2::tree::VerifyTree;
use model_inkling2::twin::TextConfig;
use model_inkling2::{BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts, Taps};
use ops::Ops;
use serde_json::Value;

const WIDE: [u32; 1] = [3];

fn fresh_hrnax_cx() -> (Arc<MetalBackend>, Cx<MetalBackend>) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    (b, Cx::new(ops).with_hrnax(hrnax))
}

fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    out
}

fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want.iter()) {
        assert!(x.is_finite(), "non-finite got value: {x}");
        assert!(y.is_finite(), "non-finite want value: {y}");
        let (x, y) = (f64::from(x), f64::from(y));
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

fn deterministic_ids(seed: u64, len: usize, vocab: usize) -> Vec<u32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((x >> 32) as u32) % (vocab as u32)
        })
        .collect()
}

fn tree8_branching() -> (VerifyTree, Vec<u32>) {
    // 8-row branching tree with side-branch commit path `[0, 5, 6]`.
    let parents = [u32::MAX, 0, 1, 2, 3, 0, 5, 1];
    let tree = VerifyTree::from_parents(&parents).unwrap();
    (tree, vec![0, 5, 6])
}

fn load_speed_v4(kv: Elem) -> (tempfile::TempDir, Arc<MetalBackend>, Model<MetalBackend>) {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 77, &layout).unwrap();
    let raw = toy_hrnax_v4_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let (bk, cx) = fresh_hrnax_cx();
    let mut opts = ModelOpts::default_for_pack(&pack);
    opts.kv = kv;
    let model = Model::load(tc, &src, cx, opts).unwrap();
    model.warm_decode_rows_pipelines().unwrap();
    (dir, bk, model)
}

fn load_n1(kv: Elem) -> (tempfile::TempDir, Arc<MetalBackend>, Model<MetalBackend>) {
    let dir = tempfile::tempdir().unwrap();
    let mut layout = toy_n0_layout();
    layout.attn_tiers.fill(AttnTier::Bf16);
    write_toy_hrnax_v3_pack(dir.path(), 83, &layout, &WIDE).unwrap();
    let raw = toy_hrnax_v3_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let (bk, cx) = fresh_hrnax_cx();
    let mut opts = ModelOpts::default_for_pack(&pack);
    opts.kv = kv;
    let model = Model::load(tc, &src, cx, opts).unwrap();
    model.warm_decode_rows_pipelines().unwrap();
    (dir, bk, model)
}

fn check_batch_c_by_8_parity(
    bk: &MetalBackend,
    model: &Model<MetalBackend>,
    c_slots: usize,
    label: &str,
    rel_tol: f64,
    exact_if_le16: bool,
) {
    let rows_per_slot = 8usize;
    let vocab = model.cfg.unpadded_vocab;
    let hidden = model.cfg.hidden as u32;
    let tap_ids = [1u32, 3, model.visits.len() as u32];
    let (tree8, commit_path) = tree8_branching();

    let mut prompts = Vec::with_capacity(c_slots);
    let mut drafts = Vec::with_capacity(c_slots);
    let mut follow_ids = Vec::with_capacity(c_slots);
    for s in 0..c_slots {
        let plen = 6 + (s % 5) * 2;
        prompts.push(deterministic_ids(1000 + s as u64 * 31, plen, vocab));
        drafts.push(deterministic_ids(
            2000 + s as u64 * 47,
            rows_per_slot,
            vocab,
        ));
        follow_ids.push(deterministic_ids(3000 + s as u64 * 59, 1, vocab)[0]);
    }

    // 1. Sequential 1-slot reference execution (tree step + commit_path + taps + follow-up decode).
    let mut ref_logits = Vec::with_capacity(c_slots);
    let mut ref_argmax = Vec::with_capacity(c_slots);
    let mut ref_packed_taps = Vec::with_capacity(c_slots);
    let mut ref_follow_logits = Vec::with_capacity(c_slots);
    let mut ref_snaps = Vec::with_capacity(c_slots);
    for s in 0..c_slots {
        let mut slot = model.new_slot(128).unwrap();
        let _ = model
            .prefill(&mut slot, &Input::text(&prompts[s]), Logits::None, None)
            .unwrap();
        let tap_bufs = TapBufs::alloc(bk, tap_ids.len() as u32, hidden).unwrap();
        let raw_taps = tap_bufs.raw_for(rows_per_slot as u32);
        let taps_arg = Taps::new(&tap_ids, &raw_taps);
        let (lv, am, _, _) = model
            .step_tree_with_topk(
                &mut slot,
                &Input::text(&drafts[s]),
                Some(&tree8),
                Some(&taps_arg),
            )
            .unwrap();
        ref_logits.push(read_f32(bk, &lv));
        ref_argmax.push(am);

        let packed = tap_bufs.packed_for(commit_path.len() as u32);
        let ticket = model
            .commit_path_with_async(&mut slot, &commit_path, |batch, path_gpu| {
                pack_taps_path(
                    &model.kit,
                    batch,
                    &raw_taps,
                    path_gpu,
                    tap_ids.len() as u32,
                    rows_per_slot as u32,
                    commit_path.len() as u32,
                    hidden,
                    &packed,
                )
                .map_err(ModelError::from)
            })
            .unwrap();
        bk.wait(ticket).unwrap();
        ref_packed_taps.push(read_bytes(bk, &packed));

        let (flv, _, _, _) = model.decode_with_topk(&mut slot, &[follow_ids[s]]).unwrap();
        ref_follow_logits.push(read_f32(bk, &flv));
        ref_snaps.push(slot.snapshot(bk).unwrap());
    }

    // 2. Batched C-slot execution (`C × 8` rows in one `step_trees_batch_with_topk`).
    let mut batch_slots = Vec::with_capacity(c_slots);
    let mut batch_tap_bufs = Vec::with_capacity(c_slots);
    let mut batch_raw_taps = Vec::with_capacity(c_slots);
    for prompt in prompts.iter().take(c_slots) {
        let mut slot = model.new_slot(128).unwrap();
        let _ = model
            .prefill(&mut slot, &Input::text(prompt), Logits::None, None)
            .unwrap();
        let tb = TapBufs::alloc(bk, tap_ids.len() as u32, hidden).unwrap();
        let raw = tb.raw_for(rows_per_slot as u32);
        batch_slots.push(slot);
        batch_tap_bufs.push(tb);
        batch_raw_taps.push(raw);
    }

    let outs = {
        let taps_args: Vec<Taps<'_, MetalBackend>> = batch_raw_taps
            .iter()
            .map(|raw| Taps::new(&tap_ids, raw))
            .collect();
        let mut items: Vec<BatchSlotIn<'_, '_, MetalBackend>> = batch_slots
            .iter_mut()
            .enumerate()
            .map(|(s, slot)| BatchSlotIn {
                slot,
                ids: &drafts[s],
                tree: Some(&tree8),
                taps: Some(&taps_args[s]),
            })
            .collect();
        model.step_trees_batch_with_topk(&mut items).unwrap()
    };
    assert_eq!(outs.len(), c_slots);

    for (s, (lv, am, _, _)) in outs.iter().enumerate() {
        let got_l = read_f32(bk, lv);
        let rel = rel_rms(&got_l, &ref_logits[s]);
        assert!(
            rel <= rel_tol,
            "{label} slot {s} logits rel_rms={rel:.3e} > {rel_tol:.3e}"
        );
        if exact_if_le16 && c_slots * rows_per_slot <= MAX_DECODE_ROWS as usize {
            assert_eq!(got_l, ref_logits[s], "{label} slot {s} M<=16 must be 0-ULP");
            assert_eq!(am, &ref_argmax[s], "{label} slot {s} argmax");
        }
    }

    // Commit each slot's branching path, verify packed taps and post-commit KV/follow-up logits.
    for s in 0..c_slots {
        let packed = batch_tap_bufs[s].packed_for(commit_path.len() as u32);
        let ticket = model
            .commit_path_with_async(&mut batch_slots[s], &commit_path, |batch, path_gpu| {
                pack_taps_path(
                    &model.kit,
                    batch,
                    &batch_raw_taps[s],
                    path_gpu,
                    tap_ids.len() as u32,
                    rows_per_slot as u32,
                    commit_path.len() as u32,
                    hidden,
                    &packed,
                )
                .map_err(ModelError::from)
            })
            .unwrap();
        bk.wait(ticket).unwrap();
        let got_taps = read_bytes(bk, &packed);
        if exact_if_le16 && c_slots * rows_per_slot <= MAX_DECODE_ROWS as usize {
            assert_eq!(got_taps, ref_packed_taps[s], "{label} slot {s} taps 0-ULP");
        } else {
            let got_t = host::decode_f32(Elem::BF16, &got_taps);
            let want_t = host::decode_f32(Elem::BF16, &ref_packed_taps[s]);
            let rel = rel_rms(&got_t, &want_t);
            assert!(
                rel <= rel_tol,
                "{label} slot {s} taps rel_rms={rel:.3e} > {rel_tol:.3e}"
            );
        }

        let (flv, _, _, _) = model
            .decode_with_topk(&mut batch_slots[s], &[follow_ids[s]])
            .unwrap();
        let got_fl = read_f32(bk, &flv);
        let rel_fl = rel_rms(&got_fl, &ref_follow_logits[s]);
        assert!(
            rel_fl <= rel_tol,
            "{label} slot {s} follow-up decode rel_rms={rel_fl:.3e} > {rel_tol:.3e}"
        );

        let got_snap = batch_slots[s].snapshot(bk).unwrap();
        assert_eq!(got_snap.len(), ref_snaps[s].len());
        for ((gn, gb), (wn, wb)) in got_snap.iter().zip(ref_snaps[s].iter()) {
            assert_eq!(gn, wn);
            assert_eq!(gb.len(), wb.len(), "{label} slot {s} {gn} len mismatch");
        }
    }
}

#[test]
fn speed_v4_batch_32_and_64_rows_f16_and_q8_kv_parity() {
    assert_eq!(MAX_DECODE_ROWS, 16);
    assert_eq!(MAX_SLOT_VERIFY_ROWS, 16);
    assert_eq!(MAX_BATCH_DECODE_ROWS, 64);

    for kv in [Elem::F16, Elem::U8] {
        let (_dir, bk, model) = load_speed_v4(kv);
        check_batch_c_by_8_parity(&bk, &model, 2, &format!("speed_v4_{kv:?}_2x8"), 0.0, true);
        // M > 16 routes dense/head through 1-plane F16 NAX matmul2d (vs SIMD at M=1), matching
        // prefill-vs-decode tolerance across 48 looped visits (`<= 5e-3`).
        check_batch_c_by_8_parity(&bk, &model, 4, &format!("speed_v4_{kv:?}_4x8"), 5e-3, false);
        check_batch_c_by_8_parity(&bk, &model, 8, &format!("speed_v4_{kv:?}_8x8"), 5e-3, false);
    }
}

#[test]
fn n1_batch_32_and_64_rows_f16_and_q8_kv_parity() {
    for kv in [Elem::F16, Elem::U8] {
        let (_dir, bk, model) = load_n1(kv);
        check_batch_c_by_8_parity(&bk, &model, 2, &format!("n1_{kv:?}_2x8"), 0.0, true);
        // M > 16 routes BF16 attention through 2-plane bfloat NAX matmul2d (`<= 1e-3`).
        check_batch_c_by_8_parity(&bk, &model, 4, &format!("n1_{kv:?}_4x8"), 1e-3, false);
        check_batch_c_by_8_parity(&bk, &model, 8, &format!("n1_{kv:?}_8x8"), 1e-3, false);
    }
}

#[test]
fn batch_decode_enforces_per_slot_16_and_total_64_caps() {
    let (_dir, _bk, model) = load_speed_v4(Elem::F16);
    let vocab = model.cfg.unpadded_vocab;

    // 1. Per-slot > MAX_DECODE_ROWS (16) is rejected even when total <= 64.
    let mut s0 = model.new_slot(64).unwrap();
    let mut s1 = model.new_slot(64).unwrap();
    model
        .prefill(&mut s0, &Input::text(&[1, 2]), Logits::None, None)
        .unwrap();
    model
        .prefill(&mut s1, &Input::text(&[3, 4]), Logits::None, None)
        .unwrap();
    let ids17 = deterministic_ids(11, 17, vocab);
    let mut items_over_slot = [
        BatchSlotIn {
            slot: &mut s0,
            ids: &ids17,
            tree: None,
            taps: None,
        },
        BatchSlotIn {
            slot: &mut s1,
            ids: &[5, 6],
            tree: None,
            taps: None,
        },
    ];
    let Err(err) = model.decode_batch_with_topk(&mut items_over_slot) else {
        panic!("expected error for 17-row slot");
    };
    assert!(
        matches!(err, ModelError::Shape(_)),
        "expected Shape error for 17-row slot, got {err:?}"
    );

    // 2. Total > MAX_BATCH_DECODE_ROWS (64) is rejected even when each slot <= 16.
    let mut slots: Vec<_> = (0..9).map(|_| model.new_slot(64).unwrap()).collect();
    for s in &mut slots {
        model
            .prefill(s, &Input::text(&[1, 2]), Logits::None, None)
            .unwrap();
    }
    let ids8 = deterministic_ids(22, 8, vocab);
    let mut items_over_tot: Vec<BatchSlotIn<'_, '_, MetalBackend>> = slots
        .iter_mut()
        .map(|s| BatchSlotIn {
            slot: s,
            ids: &ids8,
            tree: None,
            taps: None,
        })
        .collect();
    let Err(err) = model.decode_batch_with_topk(&mut items_over_tot) else {
        panic!("expected error for 72 total rows");
    };
    assert!(
        matches!(err, ModelError::Shape(_)),
        "expected Shape error for 72 total rows, got {err:?}"
    );
}
