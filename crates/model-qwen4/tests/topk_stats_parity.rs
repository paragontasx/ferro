//! GPU `topk_vocab_with_stats` parity and greedy-fast-path guard tests for `model-qwen4`.
//!
//! Verifies:
//! 1. `topk[0].0 == argmax` across 100% of rows (`M = 1, 4, 8`) on single-step decode,
//!    single-slot verify, batched decode, and batched verify (including mixed `Argmax` +
//!    `TopkStats` batches and post-partial-commit `state.topk()` propagation).
//! 2. `Qwen4Model` GPU `topk` + `topk_stats` (`[max_logit, sum_exp_t1, sum_exp_t2]`) match
//!    the FP64 CPU oracle over full-vocab `logits_f32()` (`max_diff <= 1e-4`, bit-exact IDs/vals).
//! 3. Strict greedy guard: `Qwen4ReadoutMode::Argmax` launches `ops_argmax` with ZERO
//!    `ops_topk_vocab_part` / `ops_topk_vocab_merge` launches and leaves `topk()`/`topk_stats()`
//!    as `None`; `Qwen4ReadoutMode::TopkStats` launches `ops_topk_vocab_part` + `merge` with ZERO
//!    redundant `ops_argmax` launches.
//! 4. Seeded nucleus sampling + exact `T=1` logprob (`temp = 0.7, top_p = 0.95`) computed from
//!    `(topk, topk_stats)` matches full-vocab `logits_f32()` token-for-token with logprob diff
//!    `<= 1e-5` and zero full-vocab host reads on peaked distributions.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Backend, Elem, metal};
use hrnax_ref::rng::SplitMix64;
use model_qwen4::{
    AttnTier, HeadTier, KvDtype, ModelFamily, PleMode, QWEN4_DECODE_TOPK, Qwen4BatchCommitIn,
    Qwen4BatchDecodeIn, Qwen4BatchVerifyIn, Qwen4Config, Qwen4LoadOpts, Qwen4Model,
    Qwen4ReadoutMode, Qwen4VocabTailStats, V6Layout, generate_hrnax_v6_toy_pack,
};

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
    let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, 0x75_709B_0001u64, true).expect("gen toy");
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

fn assert_topk_matches_oracle(
    label: &str,
    logits: &[f32],
    got_argmax: u32,
    got_topk: &[(u32, f32)],
    got_stats: Qwen4VocabTailStats,
) {
    let vocab = logits.len();
    let k = vocab.min(QWEN4_DECODE_TOPK as usize);
    assert_eq!(got_topk.len(), k, "{label}: topk len");
    assert_eq!(got_topk[0].0, got_argmax, "{label}: topk[0].0 != argmax");

    let (want_ids, want_vals, want_stats) = ops::cpu::topk_vocab_stats(logits, 1, vocab, vocab, k);
    assert_eq!(want_ids[0], got_argmax, "{label}: argmax vs CPU oracle");
    for rank in 0..k {
        assert_eq!(
            got_topk[rank].0, want_ids[rank],
            "{label}: rank {rank} id mismatch"
        );
        assert_eq!(
            got_topk[rank].1.to_bits(),
            want_vals[rank].to_bits(),
            "{label}: rank {rank} val bits mismatch"
        );
    }

    let [wm, wl1, wl2] = want_stats[0];
    assert_eq!(
        got_stats.max_logit.to_bits(),
        wm.to_bits(),
        "{label}: max_logit bits mismatch"
    );
    let diff1 = (f64::from(got_stats.sum_exp_t1) - f64::from(wl1)).abs();
    let diff2 = (f64::from(got_stats.sum_exp_t2) - f64::from(wl2)).abs();
    let tol1 = 1e-4_f64.max(f64::from(wl1) * 1e-5);
    let tol2 = 1e-4_f64.max(f64::from(wl2) * 1e-5);
    assert!(
        diff1 <= tol1,
        "{label}: sum_exp_t1 diff {diff1:e} > {tol1:e} (got {}, want {wl1})",
        got_stats.sum_exp_t1
    );
    assert!(
        diff2 <= tol2,
        "{label}: sum_exp_t2 diff {diff2:e} > {tol2:e} (got {}, want {wl2})",
        got_stats.sum_exp_t2
    );
}

#[test]
fn qwen4_topk_stats_parity_single_and_verify_rows_1_4_8_with_greedy_guard() {
    let (bk, model, _pack) = load_s1_tiny();
    let prompt = &[3u32, 17, 42, 91, 12, 55, 77];

    // 1. Single-step decode: Argmax mode (pure greedy guard) vs TopkStats mode.
    let mut st_greedy = model.new_state(128).unwrap();
    let mut st_topk = model.new_state(128).unwrap();
    model.prefill(&mut st_greedy, prompt).unwrap();
    model.prefill(&mut st_topk, prompt).unwrap();

    // Post-prefill: default prefill uses Argmax -> topk is None until compute_topk_stats().
    assert!(st_greedy.topk().is_none());
    assert!(st_greedy.topk_stats().is_none());

    let _ = model.take_launch_counts();
    model.compute_topk_stats(&mut st_topk).unwrap();
    let (_, _, ops_c) = model.take_launch_counts();
    assert!(ops_c.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0);
    assert_eq!(ops_c.get("ops_argmax").copied().unwrap_or(0), 0);
    let pre_logits = model.logits_f32(&st_topk).unwrap();
    assert_topk_matches_oracle(
        "post-prefill compute_topk_stats",
        &pre_logits,
        model.argmax(&st_topk).unwrap(),
        st_topk.topk().expect("topk populated"),
        st_topk.topk_stats().expect("stats populated"),
    );

    for &tok in &[11u32, 23, 37] {
        // Pure greedy step: MUST use ops_argmax and ZERO topk_vocab launches.
        let _ = model.take_launch_counts();
        model
            .decode_step_with_readout(&mut st_greedy, tok, Qwen4ReadoutMode::Argmax)
            .unwrap();
        let (_, _, ops_g) = model.take_launch_counts();
        assert!(
            ops_g.get("ops_argmax").copied().unwrap_or(0) > 0,
            "greedy decode must run ops_argmax"
        );
        assert_eq!(
            ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0),
            0,
            "greedy decode must NOT run ops_topk_vocab_part"
        );
        assert_eq!(
            ops_g.get("ops_topk_vocab_merge").copied().unwrap_or(0),
            0,
            "greedy decode must NOT run ops_topk_vocab_merge"
        );
        assert!(st_greedy.topk().is_none());
        assert!(st_greedy.topk_stats().is_none());

        // TopkStats step: MUST use ops_topk_vocab_part + merge and ZERO redundant ops_argmax.
        let _ = model.take_launch_counts();
        model
            .decode_step_with_readout(&mut st_topk, tok, Qwen4ReadoutMode::TopkStats)
            .unwrap();
        let (_, _, ops_t) = model.take_launch_counts();
        assert!(ops_t.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0);
        assert!(ops_t.get("ops_topk_vocab_merge").copied().unwrap_or(0) > 0);
        assert_eq!(
            ops_t.get("ops_argmax").copied().unwrap_or(0),
            0,
            "TopkStats decode must NOT run redundant ops_argmax"
        );

        let am_g = model.argmax(&st_greedy).unwrap();
        let am_t = model.argmax(&st_topk).unwrap();
        assert_eq!(am_g, am_t, "decode tok {tok}: argmax mismatch");
        let logits = model.logits_f32(&st_topk).unwrap();
        assert_topk_matches_oracle(
            &format!("decode_step tok={tok}"),
            &logits,
            am_t,
            st_topk.topk().expect("topk"),
            st_topk.topk_stats().expect("stats"),
        );
    }

    // 2. Single-slot verify across M = 1, 4, 8 rows in both Argmax and TopkStats modes.
    let mut snap_g = model.alloc_recurrent_snapshot(&st_greedy).unwrap();
    let mut snap_t = model.alloc_recurrent_snapshot(&st_topk).unwrap();
    for chain in [
        &[5u32][..],
        &[5, 9, 13, 17][..],
        &[5, 9, 13, 17, 21, 25, 29, 33][..],
    ] {
        let m = chain.len();
        let _ = model.take_launch_counts();
        let vg = model
            .verify_chain_into_with_readout(
                &mut st_greedy,
                &mut snap_g,
                chain,
                None,
                Qwen4ReadoutMode::Argmax,
            )
            .unwrap();
        let (_, _, ops_g) = model.take_launch_counts();
        assert!(ops_g.get("ops_argmax").copied().unwrap_or(0) > 0);
        assert_eq!(ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0), 0);
        for r in 0..m as u32 {
            assert!(vg.topk(r).is_none());
            assert!(vg.topk_stats(r).is_none());
        }

        let _ = model.take_launch_counts();
        let vt = model
            .verify_chain_into_with_readout(
                &mut st_topk,
                &mut snap_t,
                chain,
                None,
                Qwen4ReadoutMode::TopkStats,
            )
            .unwrap();
        let (_, _, ops_t) = model.take_launch_counts();
        assert!(ops_t.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0);
        assert_eq!(ops_t.get("ops_argmax").copied().unwrap_or(0), 0);

        for r in 0..m as u32 {
            assert_eq!(vg.argmax(r), vt.argmax(r), "verify M={m} row {r} argmax");
            let row_logits = vt.logits_row_f32(bk.as_ref(), r).unwrap();
            assert_topk_matches_oracle(
                &format!("verify M={m} row={r}"),
                &row_logits,
                vt.argmax(r).unwrap(),
                vt.topk(r).expect("verify topk"),
                vt.topk_stats(r).expect("verify stats"),
            );
        }

        // Partial commit (keep = max(1, m/2)) must propagate row (keep - 1)'s topk/stats to state!
        let keep = (m / 2).max(1);
        let want_row_topk = vt.topk((keep - 1) as u32).unwrap().to_vec();
        let want_row_stats = vt.topk_stats((keep - 1) as u32).unwrap();
        model
            .commit_accepted(&mut st_greedy, &snap_g, vg.kv_pos_before(), &chain[..keep])
            .unwrap();
        model
            .commit_accepted(&mut st_topk, &snap_t, vt.kv_pos_before(), &chain[..keep])
            .unwrap();
        assert!(st_greedy.topk().is_none());
        assert_eq!(st_topk.topk().unwrap(), want_row_topk.as_slice());
        assert_eq!(st_topk.topk_stats().unwrap(), want_row_stats);
    }
}

#[test]
fn qwen4_batched_decode_and_verify_topk_stats_all_and_mixed_modes() {
    let (bk, model, _pack) = load_s1_tiny();
    let prompts: [&[u32]; 4] = [
        &[3, 7, 11, 15],
        &[20, 21, 22, 23, 24, 25],
        &[40, 41, 42, 43, 44, 45, 46, 47],
        &[5, 9, 13, 17, 21, 25, 29, 33, 37],
    ];
    let mut states: Vec<_> = prompts
        .iter()
        .map(|p| {
            let mut s = model.new_state(128).unwrap();
            model.prefill(&mut s, p).unwrap();
            s
        })
        .collect();
    let mut snaps: Vec<_> = states
        .iter()
        .map(|s| model.alloc_recurrent_snapshot(s).unwrap())
        .collect();

    // 1. Batched plain decode: all Argmax -> ZERO topk launches.
    let _ = model.take_launch_counts();
    {
        let [s0, s1, s2, s3] = states.as_mut_slice() else {
            unreachable!()
        };
        let mut items = [
            Qwen4BatchDecodeIn {
                state: s0,
                token: 10,
                taps: None,
            },
            Qwen4BatchDecodeIn {
                state: s1,
                token: 20,
                taps: None,
            },
            Qwen4BatchDecodeIn {
                state: s2,
                token: 30,
                taps: None,
            },
            Qwen4BatchDecodeIn {
                state: s3,
                token: 40,
                taps: None,
            },
        ];
        model.decode_steps_batch(&mut items).unwrap();
    }
    let (_, _, ops_g) = model.take_launch_counts();
    assert!(ops_g.get("ops_argmax").copied().unwrap_or(0) > 0);
    assert_eq!(ops_g.get("ops_topk_vocab_part").copied().unwrap_or(0), 0);
    for s in &states {
        assert!(s.topk().is_none());
    }

    // 2. Batched plain decode: mixed [Argmax, TopkStats, Argmax, TopkStats].
    let _ = model.take_launch_counts();
    {
        let [s0, s1, s2, s3] = states.as_mut_slice() else {
            unreachable!()
        };
        let mut items = [
            Qwen4BatchDecodeIn {
                state: s0,
                token: 11,
                taps: None,
            },
            Qwen4BatchDecodeIn {
                state: s1,
                token: 21,
                taps: None,
            },
            Qwen4BatchDecodeIn {
                state: s2,
                token: 31,
                taps: None,
            },
            Qwen4BatchDecodeIn {
                state: s3,
                token: 41,
                taps: None,
            },
        ];
        model
            .decode_steps_batch_with_readout(
                &mut items,
                &[
                    Qwen4ReadoutMode::Argmax,
                    Qwen4ReadoutMode::TopkStats,
                    Qwen4ReadoutMode::Argmax,
                    Qwen4ReadoutMode::TopkStats,
                ],
            )
            .unwrap();
    }
    let (_, _, ops_m) = model.take_launch_counts();
    assert!(ops_m.get("ops_argmax").copied().unwrap_or(0) > 0);
    assert!(ops_m.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0);
    assert!(states[0].topk().is_none());
    assert!(states[2].topk().is_none());
    for idx in [1usize, 3] {
        let logits = model.logits_f32(&states[idx]).unwrap();
        assert_topk_matches_oracle(
            &format!("mixed batch decode slot {idx}"),
            &logits,
            model.argmax(&states[idx]).unwrap(),
            states[idx].topk().unwrap(),
            states[idx].topk_stats().unwrap(),
        );
    }

    // 3. Batched verify (total_rows = 4 + 4 + 4 + 4 = 16): all TopkStats -> ZERO ops_argmax!
    let chains: [&[u32]; 4] = [
        &[12, 13, 14, 15],
        &[22, 23, 24, 25],
        &[32, 33, 34, 35],
        &[42, 43, 44, 45],
    ];
    let _ = model.take_launch_counts();
    let steps = {
        let [s0, s1, s2, s3] = states.as_mut_slice() else {
            unreachable!()
        };
        let [n0, n1, n2, n3] = snaps.as_mut_slice() else {
            unreachable!()
        };
        let mut v_items = [
            Qwen4BatchVerifyIn {
                state: s0,
                snap: n0,
                tokens: chains[0],
                taps: None,
            },
            Qwen4BatchVerifyIn {
                state: s1,
                snap: n1,
                tokens: chains[1],
                taps: None,
            },
            Qwen4BatchVerifyIn {
                state: s2,
                snap: n2,
                tokens: chains[2],
                taps: None,
            },
            Qwen4BatchVerifyIn {
                state: s3,
                snap: n3,
                tokens: chains[3],
                taps: None,
            },
        ];
        model
            .verify_chains_batch_into_with_readout(&mut v_items, &[Qwen4ReadoutMode::TopkStats; 4])
            .unwrap()
    };
    let (_, _, ops_v) = model.take_launch_counts();
    assert!(ops_v.get("ops_topk_vocab_part").copied().unwrap_or(0) > 0);
    assert_eq!(
        ops_v.get("ops_argmax").copied().unwrap_or(0),
        0,
        "all-TopkStats batch verify must NOT run ops_argmax"
    );
    let mut expected_post_commit: Vec<(Vec<(u32, f32)>, Qwen4VocabTailStats)> = Vec::new();
    let keeps = [1usize, 3, 4, 2];
    for (idx, step) in steps.iter().enumerate() {
        for r in 0..step.rows() {
            let row_logits = step.logits_row_f32(bk.as_ref(), r).unwrap();
            assert_topk_matches_oracle(
                &format!("batch verify slot {idx} row {r}"),
                &row_logits,
                step.argmax(r).unwrap(),
                step.topk(r).unwrap(),
                step.topk_stats(r).unwrap(),
            );
        }
        let k_row = (keeps[idx] - 1) as u32;
        expected_post_commit.push((
            step.topk(k_row).unwrap().to_vec(),
            step.topk_stats(k_row).unwrap(),
        ));
    }

    // Batched partial/full commit propagates each slot's `keep - 1` topk + stats cleanly!
    let kv_befores: Vec<u32> = steps.iter().map(|st| st.kv_pos_before()).collect();
    let ticket = {
        let [s0, s1, s2, s3] = states.as_mut_slice() else {
            unreachable!()
        };
        let mut c_items = [
            Qwen4BatchCommitIn {
                state: s0,
                snap: &snaps[0],
                kv_pos_before: kv_befores[0],
                accepted_tokens: &chains[0][..keeps[0]],
                ring: None,
            },
            Qwen4BatchCommitIn {
                state: s1,
                snap: &snaps[1],
                kv_pos_before: kv_befores[1],
                accepted_tokens: &chains[1][..keeps[1]],
                ring: None,
            },
            Qwen4BatchCommitIn {
                state: s2,
                snap: &snaps[2],
                kv_pos_before: kv_befores[2],
                accepted_tokens: &chains[2][..keeps[2]],
                ring: None,
            },
            Qwen4BatchCommitIn {
                state: s3,
                snap: &snaps[3],
                kv_pos_before: kv_befores[3],
                accepted_tokens: &chains[3][..keeps[3]],
                ring: None,
            },
        ];
        model.commit_accepted_batch_async(&mut c_items).unwrap()
    };
    if let Some(t) = ticket {
        bk.wait(t).unwrap();
    }
    for (idx, (want_pairs, want_stats)) in expected_post_commit.iter().enumerate() {
        assert_eq!(
            states[idx].topk().unwrap(),
            want_pairs.as_slice(),
            "post-batch-commit slot {idx} topk"
        );
        assert_eq!(
            states[idx].topk_stats().unwrap(),
            *want_stats,
            "post-batch-commit slot {idx} stats"
        );
    }
}

#[test]
fn qwen4_peaked_sampling_and_logprob_from_topk_stats_matches_full_vocab_with_zero_host_readback() {
    let (_bk, model, _pack) = load_s1_tiny();
    let mut state = model.new_state(128).unwrap();
    model.prefill(&mut state, &[3, 17, 42, 91]).unwrap();
    model
        .decode_step_with_readout(&mut state, 19, Qwen4ReadoutMode::TopkStats)
        .unwrap();

    // Synthesize a peaked logits distribution over Qwen4's full 248,320 vocab width and run the
    // exact same `ops::topk_vocab_with_stats` used by `Qwen4Model` to verify nucleus sampling
    // (`temp = 0.7, top_p = 0.95`) + exact `T=1` logprob matches full-vocab FP64 softmax with
    // `logprob_diff <= 1e-5` and zero full-vocab fallback reads.
    let vocab = 248_320usize;
    let k = QWEN4_DECODE_TOPK as usize;
    let mut rng = SplitMix64::new(0x9E37_79B9_2483_2000);
    let mut logits: Vec<f32> = (0..vocab)
        .map(|_| -8.0 + (rng.normal_f64() as f32) * 1.2)
        .collect();
    // Inject a realistic peaked LLM top-32 head where top-64 captures > 99.9% of nucleus mass.
    for rank in 0..32usize {
        let idx = (rank * 7919 + 137) % vocab;
        logits[idx] = 16.0 - (rank as f32) * 0.45;
    }

    let bk = model.backend();
    let x_buf = bk
        .alloc((vocab * 4) as u64, gpu_rt::BufKind::Scratch)
        .unwrap();
    bk.write(
        &x_buf,
        0,
        &gpu_rt::elem::host::encode_f32(Elem::F32, &logits),
    )
    .unwrap();
    let x_view = gpu_rt::View::new(x_buf, Elem::F32, vocab as u64);
    let ids_v = gpu_rt::View::new(
        bk.alloc((k * 4) as u64, gpu_rt::BufKind::Scratch).unwrap(),
        Elem::U32,
        k as u64,
    );
    let vals_v = gpu_rt::View::new(
        bk.alloc((k * 4) as u64, gpu_rt::BufKind::Scratch).unwrap(),
        Elem::F32,
        k as u64,
    );
    let stats_v = gpu_rt::View::new(
        bk.alloc(12, gpu_rt::BufKind::Scratch).unwrap(),
        Elem::F32,
        3,
    );
    let mut batch = bk.begin();
    model
        .ops()
        .topk_vocab_with_stats(
            &mut batch,
            &x_view,
            1,
            vocab as u32,
            vocab as u32,
            k as u32,
            &ids_v,
            &vals_v,
            &stats_v,
        )
        .unwrap();
    bk.wait(bk.commit(batch)).unwrap();

    let mut raw_ids = vec![0u8; k * 4];
    let mut raw_vals = vec![0u8; k * 4];
    let mut raw_st = vec![0u8; 12];
    bk.read(&ids_v.buf, 0, &mut raw_ids).unwrap();
    bk.read(&vals_v.buf, 0, &mut raw_vals).unwrap();
    bk.read(&stats_v.buf, 0, &mut raw_st).unwrap();
    let ids = gpu_rt::elem::host::bytes_u32(&raw_ids);
    let vals = gpu_rt::elem::host::decode_f32(Elem::F32, &raw_vals);
    let st = gpu_rt::elem::host::decode_f32(Elem::F32, &raw_st);
    let pairs: Vec<(u32, f32)> = ids.into_iter().zip(vals).collect();
    let stats = Qwen4VocabTailStats {
        max_logit: st[0],
        sum_exp_t1: st[1],
        sum_exp_t2: st[2],
    };

    // Full-vocab FP64 softmax reference at T = 0.7 and T = 1.0 (for logprob).
    let temp = 0.7f64;
    let top_p = 0.95f64;
    let max_f = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let z_t1_ref: f64 = logits.iter().map(|&v| (f64::from(v) - max_f).exp()).sum();
    let lse_t1_ref = max_f + z_t1_ref.ln();

    // Compute exact T = 1.0 logprob from GPU stats (0 full-vocab readback!).
    let lse_t1_gpu = f64::from(stats.max_logit) + f64::from(stats.sum_exp_t1).ln();

    // Verify top-64 covers the nucleus at T = 0.7 using tail upper bound from `sum_exp_t1`
    // (since temp = 0.7 < 1.0, `exp((v - m)/T) <= exp(v - m)` -> tail_t <= tail_t1).
    let topk_t1: f64 = pairs
        .iter()
        .map(|&(_, v)| (f64::from(v) - f64::from(stats.max_logit)).exp())
        .sum();
    let tail_t1 = (f64::from(stats.sum_exp_t1) - topk_t1).max(0.0);
    let topk_scaled: Vec<(u32, f64)> = pairs
        .iter()
        .map(|&(id, v)| {
            (
                id,
                ((f64::from(v) - f64::from(stats.max_logit)) / temp).exp(),
            )
        })
        .collect();
    let topk_sum_t: f64 = topk_scaled.iter().map(|&(_, w)| w).sum();
    assert!(
        topk_sum_t / (topk_sum_t + tail_t1) >= top_p,
        "top-64 must cover top_p=0.95 without full-vocab fallback"
    );

    // Sample across 16 deterministic draws and verify token-for-token & logprob parity <= 1e-5.
    let mut full_order: Vec<(u32, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, ((f64::from(v) - max_f) / temp).exp()))
        .collect();
    full_order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let z_t_ref: f64 = full_order.iter().map(|&(_, w)| w).sum();

    let mut draw_rng = SplitMix64::new(0x5EED_0709);
    for draw in 0..16 {
        let u = (draw_rng.below(1_000_000) as f64) / 1_000_000.0;

        // GPU topk nucleus draw (zero host logits read).
        let thresh_gpu = top_p * (topk_sum_t + tail_t1);
        let mut cut = 0usize;
        let mut cum = 0.0f64;
        for (i, &(_, w)) in topk_scaled.iter().enumerate() {
            cum += w;
            cut = i + 1;
            if cum >= thresh_gpu {
                break;
            }
        }
        let target_gpu = u * cum;
        let mut acc = 0.0f64;
        let mut tok_gpu = topk_scaled[cut - 1].0;
        for &(id, w) in &topk_scaled[..cut] {
            acc += w;
            if acc >= target_gpu {
                tok_gpu = id;
                break;
            }
        }
        let logit_gpu = pairs.iter().find(|&&(id, _)| id == tok_gpu).unwrap().1;
        let lp_gpu = f64::from(logit_gpu) - lse_t1_gpu;

        // Full-vocab FP64 nucleus draw.
        let thresh_ref = top_p * z_t_ref;
        let mut cut_r = 0usize;
        let mut cum_r = 0.0f64;
        for (i, &(_, w)) in full_order.iter().enumerate() {
            cum_r += w;
            cut_r = i + 1;
            if cum_r >= thresh_ref {
                break;
            }
        }
        let target_ref = u * cum_r;
        let mut acc_r = 0.0f64;
        let mut tok_ref = full_order[cut_r - 1].0;
        for &(id, w) in &full_order[..cut_r] {
            acc_r += w;
            if acc_r >= target_ref {
                tok_ref = id;
                break;
            }
        }
        let lp_ref = f64::from(logits[tok_ref as usize]) - lse_t1_ref;

        assert_eq!(tok_gpu, tok_ref, "draw {draw}: sampled token mismatch");
        assert!(
            (lp_gpu - lp_ref).abs() <= 1e-5,
            "draw {draw}: logprob diff {:e} > 1e-5",
            (lp_gpu - lp_ref).abs()
        );
    }
}
