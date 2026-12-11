//! Track T5 verification for Inkling 2 readout optimizations:
//! 1. Pure greedy `tanh`-bypass (`ReadoutOpts::greedy_no_softcap()`): exact `Elem::F32` logits,
//!    `cap = 0.0` (skips `tanh` in both T8 & Zipf HR-NAX heads and skips `SOFTCAP_CUT` in plain
//!    heads), lightweight `ops.argmax` (zero `ops_topk_vocab_part`), 100% identical argmax to
//!    `f32_softcap()` across single-slot (`M = 1, 4, 8`) and batched (`M = 4, 16`) verify.
//! 2. Safety guard: requesting `skip_softcap: true` with `logits_elem: Elem::F16` is forced to
//!    exact `Elem::F32` (never F16/BF16 on greedy).
//! 3. Sampled verify `Elem::F16` logits (`ReadoutOpts::sampled_verify()`): emits `Elem::F16`
//!    softcapped logits directly into `ops.topk_vocab_with_stats(F16)` for `M >= 8` on Zipf and
//!    prerotated T8 heads (stays `Elem::F32` for `M < 8` or plain heads), matching `f32_softcap`
//!    top-64 & `stats` within F16 tolerance (`<= 2e-2` logit diff, `rel_rms <= 1e-3`), and
//!    `Model::logits_row_f32` transparently decodes `F16` fallback rows.

#![cfg(target_os = "macos")]

mod modelkit;

use std::sync::Arc;

use gpu_rt::{Elem, MetalBackend, ScratchPool, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::{Cx, Linear};
use model_inkling2::config::Config;
use model_inkling2::model::ReadoutOpts;
use model_inkling2::toypack::{
    toy_hrnax_config_json, toy_hrnax_v4_config_json, toy_speed_v4_layout, write_toy_hrnax_pack,
    write_toy_hrnax_v4_pack,
};
use model_inkling2::tree::VerifyTree;
use model_inkling2::twin::TextConfig;
use model_inkling2::{BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts};
use ops::Ops;
use serde_json::Value;

fn fresh_hrnax_cx() -> Cx<MetalBackend> {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    Cx::new(ops).with_hrnax(hrnax)
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want.iter()) {
        let (x, y) = (f64::from(x), f64::from(y));
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

fn load_t8_toy_model() -> Model<MetalBackend> {
    let dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_pack(dir.path(), 0x78_55, &[]).unwrap();
    let raw = toy_hrnax_config_json(&[]);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let cx = fresh_hrnax_cx();
    let model = Model::load(tc, &src, cx, ModelOpts::default()).unwrap();
    assert!(
        matches!(&model.head, Linear::Hrnax(h) if h.tier == hrnax_format::Tier::T8),
        "expected T8 HR-NAX head"
    );
    model
}

fn load_zipf_toy_model() -> Model<MetalBackend> {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 0x0021_9F55, &layout).unwrap();
    let raw = toy_hrnax_v4_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let cx = fresh_hrnax_cx();
    let model = Model::load(tc, &src, cx, ModelOpts::default_for_pack(&pack)).unwrap();
    assert!(
        matches!(&model.head, Linear::Zipf(_)),
        "expected Zipf HR-NAX head"
    );
    model
}

fn verify_hrnax_head_readouts(label: &str, model: &Model<MetalBackend>) {
    model.warm_decode_rows_pipelines().unwrap();

    let cap = model.cfg.logit_cap as f32;
    assert!(cap > 0.0, "{label}: test requires positive logit_cap");
    let prompt = [3u32, 7, 11, 15, 19, 23];
    let cand1 = [5u32];
    let cand4 = [5u32, 9, 13, 17];
    let cand8 = [5u32, 9, 13, 17, 21, 25, 29, 33];
    let tree8 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 3, 0, 5, 1]).unwrap();

    // 1. Single-slot verify: M = 1, M = 4, M = 8 (both chain and branching tree).
    for (case_name, ids, tree) in [
        ("m1", &cand1[..], None),
        ("m4", &cand4[..], None),
        ("m8_chain", &cand8[..], None),
        ("m8_tree", &cand8[..], Some(&tree8)),
    ] {
        let mut slot_ref = model.new_slot(64).unwrap();
        let mut slot_g = model.new_slot(64).unwrap();
        let mut slot_f16 = model.new_slot(64).unwrap();
        for s in [&mut slot_ref, &mut slot_g, &mut slot_f16] {
            model
                .prefill(s, &Input::text(&prompt), Logits::None, None)
                .unwrap();
        }

        // Reference: F32 softcapped + top-64 + stats.
        let out_ref = model
            .step_tree_with_readout(
                &mut slot_ref,
                &Input::text(ids),
                tree,
                None,
                ReadoutOpts::f32_softcap(),
            )
            .unwrap();
        assert_eq!(out_ref.logits.elem, Elem::F32);
        assert_eq!(out_ref.argmax.len(), ids.len());
        assert_eq!(out_ref.stats.len(), ids.len());

        // Greedy no-softcap (`skip_softcap = true`), even if caller accidentally requests F16:
        // MUST stay Elem::F32, skip tanh, use ops_argmax (zero ops_topk_vocab_part), match argmax.
        let _ = model.cx.ops.take_launches();
        let out_g = model
            .step_tree_with_readout(
                &mut slot_g,
                &Input::text(ids),
                tree,
                None,
                ReadoutOpts {
                    skip_softcap: true,
                    logits_elem: Elem::F16,
                },
            )
            .unwrap();
        let ops_g = model.cx.ops.take_launches();
        assert_eq!(
            out_g.logits.elem,
            Elem::F32,
            "{label}/{case_name}: greedy skip_softcap must NEVER emit F16"
        );
        assert_eq!(
            out_g.argmax, out_ref.argmax,
            "{label}/{case_name}: greedy skip_softcap argmax must match softcapped argmax"
        );
        assert!(out_g.topk.is_empty());
        assert_eq!(out_g.topk_k, 0);
        assert!(out_g.stats.is_empty());
        assert!(
            ops_g.get("ops_argmax").copied().unwrap_or(0) > 0,
            "{label}/{case_name}: greedy skip_softcap must invoke ops_argmax"
        );
        assert_eq!(
            ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0),
            0,
            "{label}/{case_name}: greedy skip_softcap must NOT invoke ops_topk_vocab_part"
        );
        // Verify raw un-softcapped logits satisfy cap * tanh(raw / cap) == ref softcapped logits.
        for r in 0..ids.len() as u32 {
            let ref_row = model.logits_row_f32(&out_ref.logits, r).unwrap();
            let raw_row = model.logits_row_f32(&out_g.logits, r).unwrap();
            let recapped: Vec<f32> = raw_row.iter().map(|&x| cap * (x / cap).tanh()).collect();
            let max_diff = ref_row
                .iter()
                .zip(recapped.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-4,
                "{label}/{case_name} row {r}: cap*tanh(raw/cap) vs ref max_diff={max_diff:e}"
            );
        }

        // Sampled verify (`ReadoutOpts::sampled_verify()`):
        // M < 8 -> Elem::F32 exact; M >= 8 -> Elem::F16 matching F32 top-64, stats, and logits_row_f32.
        let out_s = model
            .step_tree_with_readout(
                &mut slot_f16,
                &Input::text(ids),
                tree,
                None,
                ReadoutOpts::sampled_verify(),
            )
            .unwrap();
        let expected_elem = if ids.len() >= 8 { Elem::F16 } else { Elem::F32 };
        assert_eq!(
            out_s.logits.elem, expected_elem,
            "{label}/{case_name}: sampled_verify elem mismatch"
        );
        assert_eq!(out_s.topk_k, out_ref.topk_k);
        assert_eq!(out_s.topk.len(), out_ref.topk.len());
        assert_eq!(out_s.stats.len(), out_ref.stats.len());

        let k = out_ref.topk_k as usize;
        for r in 0..ids.len() {
            let ref_row = model.logits_row_f32(&out_ref.logits, r as u32).unwrap();
            let s_row = model.logits_row_f32(&out_s.logits, r as u32).unwrap();
            let row_max = ref_row
                .iter()
                .zip(s_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let row_rrms = rel_rms(&s_row, &ref_row);
            if expected_elem == Elem::F32 {
                assert_eq!(
                    row_max, 0.0,
                    "{label}/{case_name} row {r}: M<8 must be 0-ULP"
                );
            } else {
                assert!(
                    row_max <= 2e-2 && row_rrms <= 1e-3,
                    "{label}/{case_name} row {r}: F16 fallback decode max={row_max:e}, rel_rms={row_rrms:e}"
                );
            }

            // Compare top-k values and stats.
            let ref_tk = &out_ref.topk[r * k..(r + 1) * k];
            let s_tk = &out_s.topk[r * k..(r + 1) * k];
            let tk_max = ref_tk
                .iter()
                .zip(s_tk.iter())
                .map(|((_, a), (_, b))| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                tk_max <= 2e-2,
                "{label}/{case_name} row {r}: topk value max_diff={tk_max:e}"
            );
            let st_r = out_ref.stats[r];
            let st_s = out_s.stats[r];
            assert!(
                (st_s.max_logit - st_r.max_logit).abs() <= 2e-2,
                "{label}/{case_name} row {r}: stats.max_logit {} vs {}",
                st_s.max_logit,
                st_r.max_logit
            );
            let rel_t1 = (st_s.sum_exp_t1 - st_r.sum_exp_t1).abs() / st_r.sum_exp_t1.max(1e-6);
            let rel_t2 = (st_s.sum_exp_t2 - st_r.sum_exp_t2).abs() / st_r.sum_exp_t2.max(1e-6);
            assert!(
                rel_t1 <= 2e-2 && rel_t2 <= 2e-2,
                "{label}/{case_name} row {r}: stats rel_err t1={rel_t1:e}, t2={rel_t2:e}"
            );
        }
    }

    // 2. Auto-committed `decode_with_readout` (`M = 1` greedy no-softcap).
    {
        let mut s_ref = model.new_slot(64).unwrap();
        let mut s_g = model.new_slot(64).unwrap();
        model
            .prefill(&mut s_ref, &Input::text(&prompt), Logits::None, None)
            .unwrap();
        model
            .prefill(&mut s_g, &Input::text(&prompt), Logits::None, None)
            .unwrap();
        let r = model
            .decode_with_readout(&mut s_ref, &[5], ReadoutOpts::f32_softcap())
            .unwrap();
        let g = model
            .decode_with_readout(&mut s_g, &[5], ReadoutOpts::greedy_no_softcap())
            .unwrap();
        assert_eq!(g.argmax, r.argmax, "{label}/decode_with_readout argmax");
        assert_eq!(g.logits.elem, Elem::F32);
        assert!(g.topk.is_empty());
    }

    // 3. Batched verify (`step_trees_batch_with_readout`):
    //    - 2 slots × 2 rows (`M = 4 < 8`): `sampled_verify` stays `Elem::F32`.
    //    - 2 slots × 8 rows (`M = 16 >= 8`): `sampled_verify` emits `Elem::F16` on BOTH slots
    //      (verifying slot 1 `ops.copy` of F16 rows) and matches `f32_softcap` within tolerance;
    //      `greedy_no_softcap` emits `Elem::F32` + `ops_argmax` and matches argmax 100%.
    let prompt_b = [4u32, 8, 12, 16, 20, 24];
    let cand8_b = [6u32, 10, 14, 18, 22, 26, 30, 34];

    for (bname, ids_a, ids_b) in [
        ("batch_m4", &cand4[..2], &cand8_b[..2]),
        ("batch_m16", &cand8[..], &cand8_b[..]),
    ] {
        let total_m = ids_a.len() + ids_b.len();
        let mut a_ref = model.new_slot(64).unwrap();
        let mut b_ref = model.new_slot(64).unwrap();
        let mut a_g = model.new_slot(64).unwrap();
        let mut b_g = model.new_slot(64).unwrap();
        let mut a_s = model.new_slot(64).unwrap();
        let mut b_s = model.new_slot(64).unwrap();
        for s in [&mut a_ref, &mut a_g, &mut a_s] {
            model
                .prefill(s, &Input::text(&prompt), Logits::None, None)
                .unwrap();
        }
        for s in [&mut b_ref, &mut b_g, &mut b_s] {
            model
                .prefill(s, &Input::text(&prompt_b), Logits::None, None)
                .unwrap();
        }

        let mut items_ref = [
            BatchSlotIn {
                slot: &mut a_ref,
                ids: ids_a,
                tree: None,
                taps: None,
            },
            BatchSlotIn {
                slot: &mut b_ref,
                ids: ids_b,
                tree: None,
                taps: None,
            },
        ];
        let outs_ref = model
            .step_trees_batch_with_readout(&mut items_ref, ReadoutOpts::f32_softcap())
            .unwrap();

        let _ = model.cx.ops.take_launches();
        let mut items_g = [
            BatchSlotIn {
                slot: &mut a_g,
                ids: ids_a,
                tree: None,
                taps: None,
            },
            BatchSlotIn {
                slot: &mut b_g,
                ids: ids_b,
                tree: None,
                taps: None,
            },
        ];
        let outs_g = model
            .step_trees_batch_with_readout(&mut items_g, ReadoutOpts::greedy_no_softcap())
            .unwrap();
        let ops_g = model.cx.ops.take_launches();
        assert!(ops_g.get("ops_argmax").copied().unwrap_or(0) > 0);
        assert_eq!(ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0), 0);

        let mut items_s = [
            BatchSlotIn {
                slot: &mut a_s,
                ids: ids_a,
                tree: None,
                taps: None,
            },
            BatchSlotIn {
                slot: &mut b_s,
                ids: ids_b,
                tree: None,
                taps: None,
            },
        ];
        let outs_s = model
            .step_trees_batch_with_readout(&mut items_s, ReadoutOpts::sampled_verify())
            .unwrap();

        let expect_elem = if total_m >= 8 { Elem::F16 } else { Elem::F32 };
        for si in 0..2 {
            let nrows = outs_ref[si].argmax.len();
            assert_eq!(outs_g[si].logits.elem, Elem::F32);
            assert_eq!(
                outs_g[si].argmax, outs_ref[si].argmax,
                "{label}/{bname} slot {si}: batch greedy argmax mismatch"
            );
            assert!(outs_g[si].topk.is_empty());
            assert!(outs_g[si].stats.is_empty());

            assert_eq!(
                outs_s[si].logits.elem, expect_elem,
                "{label}/{bname} slot {si}: batch sampled elem mismatch"
            );
            let k = outs_ref[si].topk_k as usize;
            for r in 0..nrows {
                let ref_row = model
                    .logits_row_f32(&outs_ref[si].logits, r as u32)
                    .unwrap();
                let s_row = model.logits_row_f32(&outs_s[si].logits, r as u32).unwrap();
                let row_max = ref_row
                    .iter()
                    .zip(s_row.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let row_rrms = rel_rms(&s_row, &ref_row);
                assert!(
                    row_max <= 2e-2 && row_rrms <= 1e-3,
                    "{label}/{bname} slot {si} row {r}: batch F16 decode max={row_max:e}, rrms={row_rrms:e}"
                );
                let tk_max = outs_ref[si].topk[r * k..(r + 1) * k]
                    .iter()
                    .zip(outs_s[si].topk[r * k..(r + 1) * k].iter())
                    .map(|((_, a), (_, b))| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    tk_max <= 2e-2,
                    "{label}/{bname} slot {si} row {r}: batch topk diff={tk_max:e}"
                );
            }
        }
    }
}

#[test]
fn inkling2_t8_head_greedy_skip_softcap_and_f16_sampled_verify() {
    let model = load_t8_toy_model();
    verify_hrnax_head_readouts("t8_head", &model);
}

#[test]
fn inkling2_zipf_head_greedy_skip_softcap_and_f16_sampled_verify() {
    let model = load_zipf_toy_model();
    verify_hrnax_head_readouts("zipf_head", &model);
}

#[test]
fn inkling2_plain_head_greedy_skip_softcap_and_f32_guard() {
    let model = modelkit::tiny(modelkit::Kind::Plain).model(modelkit::fresh_cx(), Elem::F32);
    assert!(matches!(&model.head, Linear::Plain(_)));

    let prompt = [1u32, 2, 3, 4];
    let cand8 = [5u32, 6, 7, 8, 9, 10, 11, 12];

    let mut s_ref = model.new_slot(32).unwrap();
    let mut s_g = model.new_slot(32).unwrap();
    let mut s_s = model.new_slot(32).unwrap();
    for s in [&mut s_ref, &mut s_g, &mut s_s] {
        model
            .prefill(s, &Input::text(&prompt), Logits::None, None)
            .unwrap();
    }

    let out_ref = model
        .step_tree_with_readout(
            &mut s_ref,
            &Input::text(&cand8),
            None,
            None,
            ReadoutOpts::f32_softcap(),
        )
        .unwrap();

    let _ = model.cx.ops.take_launches();
    let out_g = model
        .step_tree_with_readout(
            &mut s_g,
            &Input::text(&cand8),
            None,
            None,
            ReadoutOpts::greedy_no_softcap(),
        )
        .unwrap();
    let ops_g = model.cx.ops.take_launches();
    assert_eq!(out_g.logits.elem, Elem::F32);
    assert_eq!(out_g.argmax, out_ref.argmax);
    assert!(out_g.topk.is_empty());
    assert!(ops_g.get("ops_argmax").copied().unwrap_or(0) > 0);
    assert_eq!(ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0), 0);

    // Plain head does not support fused F16 softcap -> sampled_verify must safely fall back to F32!
    let out_s = model
        .step_tree_with_readout(
            &mut s_s,
            &Input::text(&cand8),
            None,
            None,
            ReadoutOpts::sampled_verify(),
        )
        .unwrap();
    assert_eq!(out_s.logits.elem, Elem::F32);
    assert_eq!(out_s.argmax, out_ref.argmax);
}
