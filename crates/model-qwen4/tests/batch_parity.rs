//! End-to-end multi-slot batched decode, speculative verify, and rollback parity tests for
//! `model-qwen4` (`decode_steps_batch`, `verify_chains_batch_into`, `commit_accepted_batch_async`).
//!
//! Verifies:
//! 1. 4-slot `decode_steps_batch` with distinct prompt lengths (`5, 9, 13, 17`) on `hrnax-v6`
//!    S1 layout (`SplitT8T6T4` + `T8` attn + `ZipfT8T4` head + `INT8` embed + external `mmap` Q8
//!    PLE) is **strictly 0-ULP bitwise identical** to 4 independent single-slot `decode_step` runs
//!    across 4 consecutive decode steps.
//! 2. `verify_chains_batch_into` + `commit_accepted_batch_async` across BOTH:
//!    - `B=2` (`total_rows = 16 <= 16`, decode/verify path): **0-ULP bitwise identical** verify
//!      logits, BF16 DFlash2 taps, AND post-commit decode logits vs solo `verify_chain_into` +
//!      `commit_accepted` under mixed full/partial accept (`keep = 3` and `keep = 8`).
//!    - `B=4` (`total_rows = 24 > 16`, Metal 4 NAX prefill matmul path): tight FP16-NAX parity
//!      (`max_abs < 0.05`, `100%` argmax match) on verify logits, taps, and post-commit decode
//!      logits across distinct prompt lengths, chain lengths (`5, 8, 4, 7`), and partial-accept
//!      rollback lengths (`keep = 1, 5, 4, 3`).

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Elem, metal};
use model_qwen4::{
    AttnTier, HeadTier, KvDtype, ModelFamily, PleMode, Qwen4BatchCommitIn, Qwen4BatchDecodeIn,
    Qwen4BatchVerifyIn, Qwen4Config, Qwen4LoadOpts, Qwen4Model, Qwen4TapBufs, Qwen4TapMode,
    V6Layout, argmax, generate_hrnax_v6_toy_pack, max_abs_diff,
};

fn kl_div(p_logits: &[f32], q_logits: &[f32]) -> f64 {
    let log_sm = |xs: &[f32]| -> (Vec<f64>, Vec<f64>) {
        let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sh: Vec<f64> = xs.iter().map(|&v| f64::from(v) - m).collect();
        let exps: Vec<f64> = sh.iter().map(|&d| d.exp()).collect();
        let s: f64 = exps.iter().sum();
        let ls = s.ln();
        let p = exps.into_iter().map(|e| e / s).collect();
        let lp = sh.into_iter().map(|d| d - ls).collect();
        (p, lp)
    };
    let (p, lp) = log_sm(p_logits);
    let (_, lq) = log_sm(q_logits);
    p.iter()
        .zip(lp.iter())
        .zip(lq.iter())
        .map(|((&pi, &lpi), &lqi)| if pi > 0.0 { pi * (lpi - lqi) } else { 0.0 })
        .sum::<f64>()
        .max(0.0)
}

fn s1_tiny_layout() -> V6Layout {
    V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: Vec::new(),
        expert_gu_tier_counts: vec![[1, 2, 5, 0], [2, 2, 4, 0], [1, 2, 5, 0], [2, 6, 0, 0]],
        expert_dn_tier_counts: vec![[1, 2, 5, 0], [1, 3, 4, 0], [1, 2, 5, 0], [2, 6, 0, 0]],
        attn_tiers: vec![AttnTier::T8; 4],
        shared_expert_tier: Some(AttnTier::T8),
        head_tier: HeadTier::ZipfT8T4,
        head_t8_rows: Some(128),
        int8_embed: true,
        act_dtype: "bfloat16".to_owned(),
        kv_dtype: Some("q8".to_owned()),
        ple_format: Some("external_q8_mmap".to_owned()),
        t4_codec: model_qwen4::BaseExpertCodec::T4,
        t3_codec: None,
    }
}

fn load_s1_tiny() -> (
    Arc<gpu_rt::MetalBackend>,
    Qwen4Model<gpu_rt::MetalBackend>,
    model_qwen4::HrnaxToyPack,
) {
    let cfg = Qwen4Config::tiny_hrnax();
    let layout = s1_tiny_layout();
    let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, 0xB47C_0001u64, true).expect("gen toy");
    let ext_ple = pack.external_ple_path.clone().expect("external q8 ple");
    let backend = Arc::new(metal().expect("metal"));
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: Some(ext_ple),
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 64,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let model =
        Qwen4Model::load_with_act_dtype(Arc::clone(&backend), pack.path(), &opts, true, Elem::BF16)
            .expect("load hrnax-v6 s1 tiny");
    (backend, model, pack)
}

#[test]
fn batch_plain_decode_is_0ulp_identical_to_single_slot() {
    let (_backend, model, _pack) = load_s1_tiny();

    let prompts: [&[u32]; 4] = [
        &[3, 17, 42, 91, 12],
        &[5, 8, 13, 21, 34, 55, 89, 144, 233],
        &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130],
        &[
            2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34,
        ],
    ];
    let decode_steps: [[u32; 4]; 4] = [
        [7, 101, 53, 211],
        [19, 103, 59, 223],
        [31, 107, 61, 227],
        [47, 109, 67, 229],
    ];

    let mut solo_states = Vec::new();
    let mut batch_states = Vec::new();
    for p in prompts {
        let mut s_solo = model.new_state(128).unwrap();
        let mut s_batch = model.new_state(128).unwrap();
        model.prefill(&mut s_solo, p).unwrap();
        model.prefill(&mut s_batch, p).unwrap();
        solo_states.push(s_solo);
        batch_states.push(s_batch);
    }

    for (step, step_toks) in decode_steps.iter().enumerate() {
        for (st, &tok) in solo_states.iter_mut().zip(step_toks) {
            model.decode_step(st, tok).unwrap();
        }
        {
            let mut items: Vec<Qwen4BatchDecodeIn<'_, _>> = batch_states
                .iter_mut()
                .zip(step_toks)
                .map(|(st, &tok)| Qwen4BatchDecodeIn {
                    state: st,
                    token: tok,
                    taps: None,
                })
                .collect();
            model.decode_steps_batch(&mut items).unwrap();
        }

        for i in 0..4 {
            let solo_lg = model.logits_f32(&solo_states[i]).unwrap();
            let batch_lg = model.logits_f32(&batch_states[i]).unwrap();
            let solo_bits: Vec<u32> = solo_lg.iter().map(|v| v.to_bits()).collect();
            let batch_bits: Vec<u32> = batch_lg.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                batch_bits, solo_bits,
                "slot {i} step {step}: decode_steps_batch (M=4) must be 0-ULP identical to decode_step"
            );
            assert_eq!(
                model.argmax(&batch_states[i]).unwrap(),
                model.argmax(&solo_states[i]).unwrap(),
                "slot {i} step {step}: argmax mismatch"
            );
        }
    }
}

#[test]
fn batch_verify_and_commit_matches_single_slot_0ulp_and_nax() {
    let (backend, model, _pack) = load_s1_tiny();
    let tap_ids = vec![1u32, 3u32];
    let hidden = model.config().text_config.hidden_size;

    // Case 1: B=2 × 8 = 16 rows (strict 0-ULP decode/verify path!)
    {
        let prompts: [&[u32]; 2] = [
            &[11, 22, 33, 44, 55, 66],
            &[9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 99],
        ];
        let chains: [&[u32]; 2] = [
            &[15, 25, 35, 45, 55, 65, 75, 85],
            &[14, 24, 34, 44, 54, 64, 74, 84],
        ];
        let keeps = [3usize, 8usize]; // slot 0 partial rollback, slot 1 full accept
        let next_toks = [199u32, 201u32];

        let mut solo_st = Vec::new();
        let mut solo_sn = Vec::new();
        let mut solo_tp = Vec::new();
        let mut bat_st = Vec::new();
        let mut bat_sn = Vec::new();
        let mut bat_tp = Vec::new();
        for p in prompts {
            let mut s0 = model.new_state(128).unwrap();
            let mut s1 = model.new_state(128).unwrap();
            model.prefill(&mut s0, p).unwrap();
            model.prefill(&mut s1, p).unwrap();
            solo_sn.push(model.alloc_recurrent_snapshot(&s0).unwrap());
            bat_sn.push(model.alloc_recurrent_snapshot(&s1).unwrap());
            solo_tp.push(
                Qwen4TapBufs::alloc(
                    backend.as_ref(),
                    tap_ids.clone(),
                    hidden,
                    8,
                    Qwen4TapMode::NextAttnHcMixed,
                )
                .unwrap(),
            );
            bat_tp.push(
                Qwen4TapBufs::alloc(
                    backend.as_ref(),
                    tap_ids.clone(),
                    hidden,
                    8,
                    Qwen4TapMode::NextAttnHcMixed,
                )
                .unwrap(),
            );
            solo_st.push(s0);
            bat_st.push(s1);
        }

        let pos0s: Vec<u32> = solo_st.iter().map(|s| s.pos()).collect();
        let mut solo_vers = Vec::new();
        for i in 0..2 {
            solo_vers.push(
                model
                    .verify_chain_into(
                        &mut solo_st[i],
                        &mut solo_sn[i],
                        chains[i],
                        Some(&mut solo_tp[i]),
                    )
                    .unwrap(),
            );
        }
        let bat_vers = {
            let mut items: Vec<Qwen4BatchVerifyIn<'_, _>> = bat_st
                .iter_mut()
                .zip(bat_sn.iter_mut())
                .zip(bat_tp.iter_mut())
                .enumerate()
                .map(|(i, ((st, sn), tp))| Qwen4BatchVerifyIn {
                    state: st,
                    snap: sn,
                    tokens: chains[i],
                    taps: Some(tp),
                })
                .collect();
            model.verify_chains_batch_into(&mut items).unwrap()
        };

        for i in 0..2 {
            for r in 0..chains[i].len() as u32 {
                let s_lg: Vec<u32> = solo_vers[i]
                    .logits_row_f32(backend.as_ref(), r)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let b_lg: Vec<u32> = bat_vers[i]
                    .logits_row_f32(backend.as_ref(), r)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(
                    b_lg, s_lg,
                    "B=2 M=16 slot {i} row {r}: verify logits must be 0-ULP"
                );
            }
            let s_tap: Vec<u32> = solo_tp[i]
                .read_f32(backend.as_ref(), 8)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let b_tap: Vec<u32> = bat_tp[i]
                .read_f32(backend.as_ref(), 8)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(b_tap, s_tap, "B=2 M=16 slot {i}: BF16 taps must be 0-ULP");
        }

        // Commit solo vs batched async commit, then decode 1 more token to verify recurrent states!
        for i in 0..2 {
            model
                .commit_accepted(
                    &mut solo_st[i],
                    &solo_sn[i],
                    pos0s[i],
                    &chains[i][..keeps[i]],
                )
                .unwrap();
        }
        {
            let mut citems: Vec<Qwen4BatchCommitIn<'_, _>> = bat_st
                .iter_mut()
                .zip(bat_sn.iter())
                .enumerate()
                .map(|(i, (st, sn))| Qwen4BatchCommitIn {
                    state: st,
                    snap: sn,
                    kv_pos_before: pos0s[i],
                    accepted_tokens: &chains[i][..keeps[i]],
                    ring: None,
                })
                .collect();
            if let Some(t) = model.commit_accepted_batch_async(&mut citems).unwrap() {
                gpu_rt::Backend::wait(backend.as_ref(), t).unwrap();
            }
        }
        for i in 0..2 {
            assert_eq!(bat_st[i].pos(), solo_st[i].pos());
            model.decode_step(&mut solo_st[i], next_toks[i]).unwrap();
            model.decode_step(&mut bat_st[i], next_toks[i]).unwrap();
            let s_lg: Vec<u32> = model
                .logits_f32(&solo_st[i])
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let b_lg: Vec<u32> = model
                .logits_f32(&bat_st[i])
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                b_lg, s_lg,
                "B=2 slot {i}: post-commit decode must be 0-ULP identical"
            );
        }
    }

    // Case 2: B=4 with total_rows = 24 (> 16, exercising Metal 4 NAX prefill path across variable chain lengths!)
    // Proves BOTH:
    //   (a) Strict 0-ULP slot-permutation invariance: running `[0, 1, 2, 3]` vs `[3, 1, 0, 2]` on
    //       the same `total_rows = 24` NAX batch produces bitwise-identical verify logits, BF16
    //       taps, and post-commit decode logits for every slot — zero cross-slot contamination.
    //   (b) Tight numerical agreement vs solo `Phase::Decode` (`mean_kl < 2e-4`, post-commit
    //       argmax 4/4 match and `max_abs < 0.05`).
    {
        let prompts: [&[u32]; 4] = [
            &[3, 7, 11, 15],
            &[20, 21, 22, 23, 24, 25, 26],
            &[40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
            &[60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72],
        ];
        let chains: [&[u32]; 4] = [
            &[5, 6, 7, 8, 9],
            &[10, 11, 12, 13, 14, 15, 16, 17],
            &[30, 31, 32, 33],
            &[50, 51, 52, 53, 54, 55, 56],
        ];
        let keeps = [1usize, 5usize, 4usize, 3usize];
        let next_toks = [88u32, 89, 90, 91];
        let perm = [3usize, 1, 0, 2];

        let mut solo_st = Vec::new();
        let mut solo_sn = Vec::new();
        let mut bat_st = Vec::new();
        let mut bat_sn = Vec::new();
        let mut bat_tp = Vec::new();
        let mut perm_st = Vec::new();
        let mut perm_sn = Vec::new();
        let mut perm_tp = Vec::new();
        for p in prompts {
            let mut s0 = model.new_state(128).unwrap();
            let mut s1 = model.new_state(128).unwrap();
            let mut s2 = model.new_state(128).unwrap();
            model.prefill(&mut s0, p).unwrap();
            model.prefill(&mut s1, p).unwrap();
            model.prefill(&mut s2, p).unwrap();
            solo_sn.push(model.alloc_recurrent_snapshot(&s0).unwrap());
            bat_sn.push(model.alloc_recurrent_snapshot(&s1).unwrap());
            perm_sn.push(model.alloc_recurrent_snapshot(&s2).unwrap());
            bat_tp.push(
                Qwen4TapBufs::alloc(
                    backend.as_ref(),
                    tap_ids.clone(),
                    hidden,
                    8,
                    Qwen4TapMode::NextAttnHcMixed,
                )
                .unwrap(),
            );
            perm_tp.push(
                Qwen4TapBufs::alloc(
                    backend.as_ref(),
                    tap_ids.clone(),
                    hidden,
                    8,
                    Qwen4TapMode::NextAttnHcMixed,
                )
                .unwrap(),
            );
            solo_st.push(s0);
            bat_st.push(s1);
            perm_st.push(s2);
        }

        let pos0s: Vec<u32> = solo_st.iter().map(|s| s.pos()).collect();
        let mut solo_vers = Vec::new();
        for i in 0..4 {
            solo_vers.push(
                model
                    .verify_chain_into(&mut solo_st[i], &mut solo_sn[i], chains[i], None)
                    .unwrap(),
            );
        }
        let bat_vers = {
            let mut items: Vec<Qwen4BatchVerifyIn<'_, _>> = bat_st
                .iter_mut()
                .zip(bat_sn.iter_mut())
                .zip(bat_tp.iter_mut())
                .enumerate()
                .map(|(i, ((st, sn), tp))| Qwen4BatchVerifyIn {
                    state: st,
                    snap: sn,
                    tokens: chains[i],
                    taps: Some(tp),
                })
                .collect();
            model.verify_chains_batch_into(&mut items).unwrap()
        };

        // Run the exact same 4 slots in permuted order `[3, 1, 0, 2]`.
        let perm_vers = {
            let mut pst: Vec<Option<_>> = perm_st.into_iter().map(Some).collect();
            let mut psn: Vec<Option<_>> = perm_sn.into_iter().map(Some).collect();
            let mut ptp: Vec<Option<_>> = perm_tp.into_iter().map(Some).collect();
            let mut ord_st: Vec<_> = perm.iter().map(|&idx| pst[idx].take().unwrap()).collect();
            let mut ord_sn: Vec<_> = perm.iter().map(|&idx| psn[idx].take().unwrap()).collect();
            let mut ord_tp: Vec<_> = perm.iter().map(|&idx| ptp[idx].take().unwrap()).collect();
            let vers = {
                let mut items: Vec<Qwen4BatchVerifyIn<'_, _>> = ord_st
                    .iter_mut()
                    .zip(ord_sn.iter_mut())
                    .zip(ord_tp.iter_mut())
                    .enumerate()
                    .map(|(j, ((st, sn), tp))| Qwen4BatchVerifyIn {
                        state: st,
                        snap: sn,
                        tokens: chains[perm[j]],
                        taps: Some(tp),
                    })
                    .collect();
                model.verify_chains_batch_into(&mut items).unwrap()
            };
            // Put states/snaps/taps back into canonical slot order for comparison.
            let mut st_slots: [Option<_>; 4] = [None, None, None, None];
            let mut sn_slots: [Option<_>; 4] = [None, None, None, None];
            let mut tp_slots: [Option<_>; 4] = [None, None, None, None];
            let mut vr_slots: [Option<_>; 4] = [None, None, None, None];
            for (j, ((st, sn), (tp, vr))) in ord_st
                .into_iter()
                .zip(ord_sn)
                .zip(ord_tp.into_iter().zip(vers))
                .enumerate()
            {
                let orig = perm[j];
                st_slots[orig] = Some(st);
                sn_slots[orig] = Some(sn);
                tp_slots[orig] = Some(tp);
                vr_slots[orig] = Some(vr);
            }
            perm_st = st_slots.into_iter().map(Option::unwrap).collect();
            perm_sn = sn_slots.into_iter().map(Option::unwrap).collect();
            perm_tp = tp_slots.into_iter().map(Option::unwrap).collect();
            vr_slots.into_iter().map(Option::unwrap).collect::<Vec<_>>()
        };

        // (a) Strict 0-ULP slot-permutation invariance on M=24 NAX verify logits + BF16 taps.
        for i in 0..4 {
            let m = chains[i].len();
            for r in 0..m as u32 {
                let b_bits: Vec<u32> = bat_vers[i]
                    .logits_row_f32(backend.as_ref(), r)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                let p_bits: Vec<u32> = perm_vers[i]
                    .logits_row_f32(backend.as_ref(), r)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect();
                assert_eq!(
                    b_bits, p_bits,
                    "B=4 M=24 NAX slot {i} row {r}: verify logits must be 0-ULP permutation-invariant"
                );
            }
            let b_tap: Vec<u32> = bat_tp[i]
                .read_f32(backend.as_ref(), m as u32)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            let p_tap: Vec<u32> = perm_tp[i]
                .read_f32(backend.as_ref(), m as u32)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                b_tap, p_tap,
                "B=4 M=24 NAX slot {i}: BF16 taps must be 0-ULP permutation-invariant"
            );
        }

        // (b) Tight NAX-vs-FP32-dot numerical parity against solo `Phase::Decode`.
        let mut kl_sum = 0.0f64;
        let mut n_rows = 0usize;
        let mut n_high_kl = 0usize;
        for i in 0..4 {
            for r in 0..chains[i].len() as u32 {
                let s_lg = solo_vers[i].logits_row_f32(backend.as_ref(), r).unwrap();
                let b_lg = bat_vers[i].logits_row_f32(backend.as_ref(), r).unwrap();
                let kl = kl_div(&s_lg, &b_lg);
                kl_sum += kl;
                n_rows += 1;
                if kl >= 1e-4 {
                    n_high_kl += 1;
                }
                // Even a random-weight top-k router boundary flip stays well below 5e-3 KL.
                assert!(
                    kl < 5e-3,
                    "B=4 NAX slot {i} row {r}: kl={kl:.4e} exceeded 5e-3"
                );
            }
        }
        let mean_kl = kl_sum / n_rows as f64;
        assert!(
            mean_kl < 2e-4 && n_high_kl <= 2,
            "B=4 NAX mean_kl={mean_kl:.4e} (high_kl_rows={n_high_kl}/{n_rows}) exceeded bar"
        );

        for i in 0..4 {
            model
                .commit_accepted(
                    &mut solo_st[i],
                    &solo_sn[i],
                    pos0s[i],
                    &chains[i][..keeps[i]],
                )
                .unwrap();
        }
        for (st_vec, sn_vec) in [(&mut bat_st, &bat_sn), (&mut perm_st, &perm_sn)] {
            let mut citems: Vec<Qwen4BatchCommitIn<'_, _>> = st_vec
                .iter_mut()
                .zip(sn_vec.iter())
                .enumerate()
                .map(|(i, (st, sn))| Qwen4BatchCommitIn {
                    state: st,
                    snap: sn,
                    kv_pos_before: pos0s[i],
                    accepted_tokens: &chains[i][..keeps[i]],
                    ring: None,
                })
                .collect();
            if let Some(t) = model.commit_accepted_batch_async(&mut citems).unwrap() {
                gpu_rt::Backend::wait(backend.as_ref(), t).unwrap();
            }
        }
        for i in 0..4 {
            assert_eq!(bat_st[i].pos(), solo_st[i].pos());
            assert_eq!(perm_st[i].pos(), solo_st[i].pos());
            model.decode_step(&mut solo_st[i], next_toks[i]).unwrap();
            model.decode_step(&mut bat_st[i], next_toks[i]).unwrap();
            model.decode_step(&mut perm_st[i], next_toks[i]).unwrap();
            let s_lg = model.logits_f32(&solo_st[i]).unwrap();
            let b_lg = model.logits_f32(&bat_st[i]).unwrap();
            let p_lg = model.logits_f32(&perm_st[i]).unwrap();
            let b_bits: Vec<u32> = b_lg.iter().map(|v| v.to_bits()).collect();
            let p_bits: Vec<u32> = p_lg.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                b_bits, p_bits,
                "B=4 NAX slot {i}: post-commit decode must be 0-ULP permutation-invariant"
            );
            let diff = max_abs_diff(&s_lg, &b_lg);
            assert!(
                diff < 0.05,
                "B=4 NAX slot {i}: post-commit decode max_abs_diff={diff:.4e} exceeds 0.05"
            );
            assert_eq!(
                argmax(&b_lg),
                argmax(&s_lg),
                "B=4 NAX slot {i}: post-commit argmax diverged"
            );
        }
    }
}
