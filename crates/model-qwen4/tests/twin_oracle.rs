//! End-to-end verification tests for `model-qwen4`:
//! 1. Multi-dialect admission (HF BF16, MLX-LM, MLX-VLM mixed-bit `oQ4e-mtp`, external `--ple-path`,
//!    lossy 4-bit PLE refusal, and `--allow-lossy-ple` opt-in).
//! 2. Exact preflight memory bills for 32 GiB Mac and 128 GiB M5 Max profiles.
//! 3. PLE hash parity between batch prefill and token-by-token decode across embedded EOS resets.
//! 4. End-to-end FP32 CPU Twin prefill vs incremental cached decode parity across BOTH
//!    dense QSA (`L <= indexer_budget`) and sparse QSA (`L > indexer_budget`).
//! 5. Speculative rollback snapshot/restore bitwise equivalence.
//! 6. MLX affine toy pack vs BF16 toy pack decode smoke & logit correlation test.

use model_qwen4::{
    AdmitOpts, Dialect, GIB, KvDtype, MIB, PleFormat, PleHashParams, PleMode, PleSource,
    Qwen4BillParams, Qwen4Config, Qwen4Error, Qwen4WeightBytes, ToyPackKind, TwinModel,
    WeightFormat, admit_dir, argmax, compute_bill, generate_toy_pack,
    kv_and_indexer_bytes_per_slot, max_abs_diff, recurrent_state_bytes_per_slot,
    write_external_ple_bf16, write_external_ple_q8,
};

const SEED: u64 = 0x0000_0000_C0DE_435B;

#[test]
fn admit_all_dialects_and_lossless_ple_guard() {
    let cfg = Qwen4Config::tiny_toy();

    // 1. Official HF BF16 sharded pack (with model.safetensors.index.json)
    let hf_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen hf");
    let hf_rep = admit_dir(hf_pack.path(), &AdmitOpts::text_only()).expect("admit hf");
    assert_eq!(hf_rep.dialect, Dialect::OfficialHf);
    assert_eq!(hf_rep.weight_format, WeightFormat::Bf16);
    assert_eq!(hf_rep.ple_format, PleFormat::Bf16);
    assert_eq!(hf_rep.ple_source, PleSource::Bundled);
    assert!(hf_rep.has_stored_ple_hash_buffers);
    assert!(hf_rep.core_bytes > 0 && hf_rep.ple_bytes > 0);

    // 2. MLX-LM 4-bit with lossy 4-bit bundled PLE -> MUST BE REFUSED by default!
    let mlx_lossy = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 4,
            group_size: 16,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx lossy");
    let err = admit_dir(mlx_lossy.path(), &AdmitOpts::text_only())
        .expect_err("lossy 4-bit PLE must be refused by default");
    match &err {
        Qwen4Error::LossyPleRefused { bits, .. } => assert_eq!(*bits, 4),
        other => panic!("expected LossyPleRefused, got {other:?}"),
    }
    let msg = err.to_string();
    assert!(
        msg.contains("--ple-path"),
        "error must mention --ple-path: {msg}"
    );
    assert!(
        msg.contains("--allow-lossy-ple"),
        "error must mention --allow-lossy-ple: {msg}"
    );

    // 3. Same lossy MLX-LM pack with explicit `--allow-lossy-ple` opt-in -> ADMITTED as LossyQ4.
    let mut opt_in = AdmitOpts::text_only();
    opt_in.allow_lossy_ple = true;
    let rep_opt_in = admit_dir(mlx_lossy.path(), &opt_in).expect("admit with allow_lossy_ple");
    assert_eq!(rep_opt_in.dialect, Dialect::MlxLm);
    assert_eq!(rep_opt_in.ple_format, PleFormat::LossyQ4);
    assert_eq!(rep_opt_in.ple_source, PleSource::Bundled);

    // 4. Same lossy MLX-LM pack WITH external lossless Q8 `--ple-path` -> ADMITTED as Q8!
    let ext_dir = tempfile::TempDir::new().expect("ext tempdir");
    let ext_q8 = ext_dir.path().join("ple_ngram_q8.safetensors");
    write_external_ple_q8(&ext_q8, &cfg, SEED).expect("write ext q8");
    let mut with_ext = AdmitOpts::text_only();
    with_ext.ple_path = Some(ext_q8.clone());
    let rep_ext = admit_dir(mlx_lossy.path(), &with_ext).expect("admit with external Q8 PLE");
    assert_eq!(rep_ext.dialect, Dialect::MlxLm);
    assert_eq!(rep_ext.ple_format, PleFormat::Q8);
    assert_eq!(rep_ext.ple_source, PleSource::ExternalFile(ext_q8));
    assert!(rep_ext.ple_bytes > 0);

    // 5. MLX-VLM mixed-bit (`oQ4e-mtp` style: 4/6/8-bit + BF16 routers) with external BF16 PLE.
    let mlx_vlm = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxVlmMixed {
            default_bits: 4,
            group_size: 16,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx vlm");
    // Default refuses 4-bit bundled PLE.
    assert!(matches!(
        admit_dir(mlx_vlm.path(), &AdmitOpts::text_only()),
        Err(Qwen4Error::LossyPleRefused { bits: 4, .. })
    ));
    let ext_bf16 = ext_dir.path().join("ple_ngram_bf16.safetensors");
    write_external_ple_bf16(&ext_bf16, &cfg, SEED).expect("write ext bf16");
    let mut with_bf16 = AdmitOpts::text_only();
    with_bf16.ple_path = Some(ext_bf16.clone());
    let rep_vlm = admit_dir(mlx_vlm.path(), &with_bf16).expect("admit mlx vlm + ext bf16");
    assert_eq!(rep_vlm.dialect, Dialect::MlxVlm);
    assert_eq!(rep_vlm.weight_format, WeightFormat::Mixed);
    assert_eq!(rep_vlm.ple_format, PleFormat::Bf16);
    assert_eq!(rep_vlm.ple_source, PleSource::ExternalFile(ext_bf16));

    // 6. MLX-VLM with lossless 8-bit bundled PLE -> ADMITTED directly.
    let mlx_vlm_q8ple = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxVlmMixed {
            default_bits: 4,
            group_size: 16,
            ple_bits: 8,
        },
        SEED,
    )
    .expect("gen mlx vlm q8 ple");
    let rep_q8ple = admit_dir(mlx_vlm_q8ple.path(), &AdmitOpts::text_only()).expect("admit q8 ple");
    assert_eq!(rep_q8ple.ple_format, PleFormat::Q8);
    assert_eq!(rep_q8ple.ple_source, PleSource::Bundled);
}

#[test]
fn preflight_bill_32g_and_128g_exact_numbers() {
    let cfg = Qwen4Config::full_35b_a3b();
    let tc = &cfg.text_config;

    // Recurrent state (matching actual GPU F32 conv rings + QSA indexer k_raw_tail):
    // exact 63.11 MiB (66,179,072 bytes).
    let rec = recurrent_state_bytes_per_slot(tc);
    assert_eq!(rec, 66_179_072);
    let rec_mib = rec as f64 / MIB as f64;
    assert!((rec_mib - 63.11).abs() < 0.01, "rec={rec_mib:.4} MiB");

    // 128K Q8 KV (with F32 per-head scales) + indexer + recurrent = 1.41 GiB.
    let kv_128k_q8 = kv_and_indexer_bytes_per_slot(tc, 131_072, KvDtype::Q8);
    let slot_128k_q8 = (kv_128k_q8 + rec) as f64 / GIB as f64;
    assert!(
        (slot_128k_q8 - 1.41).abs() < 0.01,
        "128K Q8={slot_128k_q8:.4} GiB"
    );

    // 1M Q8 KV (with F32 per-head scales) + indexer + recurrent = ~10.84 GiB.
    let kv_1m_q8 = kv_and_indexer_bytes_per_slot(tc, 1_048_576, KvDtype::Q8);
    let slot_1m_q8 = (kv_1m_q8 + rec) as f64 / GIB as f64;
    assert!(
        (slot_1m_q8 - 10.84).abs() < 0.02,
        "1M Q8={slot_1m_q8:.4} GiB"
    );

    // 32G Compact profile (~21.51 GiB total wired, 0 GiB wired PLE).
    let ple_q8 = (19.65 * GIB as f64).round() as u64;
    let w32 = Qwen4WeightBytes {
        core_bytes: (18.90 * GIB as f64).round() as u64,
        ple_disk_bytes: ple_q8,
        vision_bytes: (0.43 * GIB as f64).round() as u64,
        drafter_bytes: (0.48 * GIB as f64).round() as u64,
    };
    let bill_32 = compute_bill(&cfg, w32, Qwen4BillParams::profile_32g_compact());
    assert_eq!(bill_32.ple_wired_bytes, 0);
    assert_eq!(bill_32.ple_disk_bytes, ple_q8);
    assert!(
        (bill_32.total_wired_gib() - 21.51).abs() < 0.02,
        "32G compact={:.3} GiB",
        bill_32.total_wired_gib()
    );

    // 32G Vision+Draft profile (~22.58 GiB total wired, rollback snapshot == recurrent state).
    let bill_32_vd = compute_bill(&cfg, w32, Qwen4BillParams::profile_32g_vision_draft());
    assert_eq!(
        bill_32_vd.rollback_snapshot_bytes,
        bill_32_vd.recurrent_state_bytes
    );
    assert!(
        (bill_32_vd.total_wired_gib() - 22.58).abs() < 0.02,
        "32G vision+draft={:.3} GiB",
        bill_32_vd.total_wired_gib()
    );

    // 128G Daily Driver (2 x 256K Q8, resident Q8 PLE, ~55.15 GiB).
    let w128 = Qwen4WeightBytes {
        core_bytes: (26.55 * GIB as f64).round() as u64,
        ple_disk_bytes: ple_q8,
        vision_bytes: (0.83 * GIB as f64).round() as u64,
        drafter_bytes: (0.48 * GIB as f64).round() as u64,
    };
    let bill_128_daily = compute_bill(&cfg, w128, Qwen4BillParams::profile_128g_daily());
    assert_eq!(bill_128_daily.ple_wired_bytes, ple_q8);
    assert!(
        (bill_128_daily.total_wired_gib() - 55.15).abs() < 0.05,
        "128G daily={:.3} GiB",
        bill_128_daily.total_wired_gib()
    );

    // 128G 1M Ctx with resident BF16 PLE (~79.41 GiB).
    let ple_bf16 = (38.15 * GIB as f64).round() as u64;
    let w128_bf16 = Qwen4WeightBytes {
        ple_disk_bytes: ple_bf16,
        ..w128
    };
    let mut p5 = Qwen4BillParams::profile_128g_1m();
    p5.ple_mode = PleMode::Resident;
    let bill_p5 = compute_bill(&cfg, w128_bf16, p5);
    assert_eq!(bill_p5.ple_wired_bytes, ple_bf16);
    assert!(
        (bill_p5.total_wired_gib() - 79.41).abs() < 0.05,
        "128G BF16 PLE + 1M={:.3} GiB",
        bill_p5.total_wired_gib()
    );
}

#[test]
fn ple_hash_prefill_vs_decode_with_embedded_eos() {
    let eos = 248_044u32;
    let params = PleHashParams::compute(248_320, 3, 8, 10_000_000, 0, 1234, eos).expect("ple hash");
    let tokens = [
        100, 200, 300, 400, eos, 500, 600, 700, eos, 800, 900, 1000, 1100,
    ];

    let batch_vec = params.hash_prefill_vectorized(&tokens);
    let mut st = params.init_state();
    let mut step_out = Vec::with_capacity(tokens.len());
    for &t in &tokens {
        step_out.push(params.hash_step(&mut st, t));
    }
    assert_eq!(batch_vec, step_out);

    // Also verify post-EOS token `500` has identical hash to starting a fresh sequence `[500, 600, 700]`.
    let fresh = params.hash_prefill_vectorized(&[500, 600, 700]);
    assert_eq!(batch_vec[5], fresh[0]);
    assert_eq!(batch_vec[6], fresh[1]);
    assert_eq!(batch_vec[7], fresh[2]);
}

#[test]
fn twin_prefill_vs_incremental_decode_dense_and_sparse_qsa() {
    let cfg = Qwen4Config::tiny_toy();
    assert_eq!(cfg.text_config.indexer_budget, 8);
    assert_eq!(cfg.text_config.indexer_compress_ratio, 4);

    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen toy");
    let (_rep, model) =
        TwinModel::load_dir(pack.path(), &AdmitOpts::text_only()).expect("load twin");

    // Case A: Dense QSA (`L = 6 <= budget = 8`), including an embedded EOS (`2`) to exercise PLE reset.
    let dense_seq = [5u32, 12, 2, 19, 31, 7];
    let mut st_prefill = model.new_state();
    let prefill_logits = model
        .prefill(&mut st_prefill, &dense_seq)
        .expect("dense prefill");

    let mut st_decode = model.new_state();
    let mut decode_logits = Vec::with_capacity(dense_seq.len());
    for &tok in &dense_seq {
        decode_logits.push(
            model
                .decode_step(&mut st_decode, tok)
                .expect("dense decode"),
        );
    }

    let mut max_err_dense = 0.0f32;
    for t in 0..dense_seq.len() {
        let diff = max_abs_diff(&prefill_logits[t], &decode_logits[t]);
        max_err_dense = max_err_dense.max(diff);
        assert_eq!(
            argmax(&prefill_logits[t]),
            argmax(&decode_logits[t]),
            "dense argmax mismatch at pos {t}"
        );
    }
    assert!(
        max_err_dense < 1e-4,
        "dense prefill vs decode max_abs_diff = {max_err_dense}"
    );

    // Case B: Sparse QSA (`L = 14 > budget = 8`, `compress = 4` -> 3 complete groups + 2 tail tokens!).
    // Also crosses multiple PLE dilated conv frames (`(4-1)*3 = 9`) and an embedded EOS!
    let sparse_seq = [4u32, 9, 17, 25, 33, 2, 41, 49, 57, 6, 14, 22, 30, 38];
    let mut st_sp_prefill = model.new_state();
    let sp_prefill_logits = model
        .prefill(&mut st_sp_prefill, &sparse_seq)
        .expect("sparse prefill");

    let mut st_sp_decode = model.new_state();
    let mut sp_decode_logits = Vec::with_capacity(sparse_seq.len());
    for &tok in &sparse_seq {
        sp_decode_logits.push(
            model
                .decode_step(&mut st_sp_decode, tok)
                .expect("sparse decode"),
        );
    }

    // Confirm sparse indexer actually built 3 complete groups (`14 / 4 = 3`) and 2 tail tokens,
    // and selects strictly `budget + tail = 8 + 2 = 10` (< 14) positions!
    let qsa_state = st_sp_decode.qsa_states[3]
        .as_ref()
        .expect("layer 3 QSA state");
    let idx_k_len = (cfg.text_config.indexer_kv_heads * cfg.text_config.indexer_head_dim) as usize;
    assert_eq!(qsa_state.seq_len, 14);
    assert_eq!(qsa_state.idx_k_groups.len() / idx_k_len, 3);
    assert_eq!(qsa_state.idx_k_raw_tail.len() / idx_k_len, 2);
    if let model_qwen4::twin::AttnBlockWeights::Qsa(ref qsa_w) = model.layers[3].attn {
        let q_idx_probe = vec![
            0.25f32;
            (cfg.text_config.indexer_n_heads * cfg.text_config.indexer_head_dim)
                as usize
        ];
        let sel = qsa_w.select_positions(qsa_state, &q_idx_probe, 13);
        assert_eq!(
            sel.len(),
            10,
            "expected budget(8) + unfinished tail(2) = 10 positions"
        );
        assert_eq!(
            &sel[8..],
            &[12, 13],
            "unfinished tail [12, 13] must always be appended"
        );
    } else {
        panic!("layer 3 must be QSA");
    }

    let mut max_err_sparse = 0.0f32;
    for t in 0..sparse_seq.len() {
        let diff = max_abs_diff(&sp_prefill_logits[t], &sp_decode_logits[t]);
        max_err_sparse = max_err_sparse.max(diff);
        assert_eq!(
            argmax(&sp_prefill_logits[t]),
            argmax(&sp_decode_logits[t]),
            "sparse argmax mismatch at pos {t}"
        );
    }
    assert!(
        max_err_sparse < 1e-4,
        "sparse prefill vs decode max_abs_diff = {max_err_sparse}"
    );

    // Also test hybrid: prefill first 9 tokens (crossing budget=8), then decode remaining 5!
    let mut st_hybrid = model.new_state();
    let mut hybrid_logits = model
        .prefill(&mut st_hybrid, &sparse_seq[..9])
        .expect("hybrid prefill");
    for &tok in &sparse_seq[9..] {
        hybrid_logits.push(
            model
                .decode_step(&mut st_hybrid, tok)
                .expect("hybrid decode"),
        );
    }
    let mut max_err_hybrid = 0.0f32;
    for t in 0..sparse_seq.len() {
        let diff = max_abs_diff(&hybrid_logits[t], &sp_decode_logits[t]);
        max_err_hybrid = max_err_hybrid.max(diff);
        assert_eq!(argmax(&hybrid_logits[t]), argmax(&sp_decode_logits[t]));
    }
    assert!(
        max_err_hybrid < 1e-4,
        "hybrid prefill+decode max_abs_diff = {max_err_hybrid}"
    );

    println!(
        "PARITY: dense_max_abs={max_err_dense:.3e} sparse_max_abs={max_err_sparse:.3e} hybrid_max_abs={max_err_hybrid:.3e}"
    );
}

#[test]
fn twin_state_snapshot_and_rollback_is_bitwise_identical() {
    let cfg = Qwen4Config::tiny_toy();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen toy");
    let (_rep, model) =
        TwinModel::load_dir(pack.path(), &AdmitOpts::text_only()).expect("load twin");

    let prefix = [3u32, 8, 15, 22, 29];
    let tail_a = [36u32, 43, 50, 57];
    let tail_b = [11u32, 18, 25, 32];

    let mut st = model.new_state();
    model.prefill(&mut st, &prefix).expect("prefill prefix");
    let snap = st.snapshot();

    // Advance along tentative branch A (simulating rejected speculative draft tokens).
    let mut logits_run1 = Vec::new();
    for &tok in &tail_a {
        logits_run1.push(model.decode_step(&mut st, tok).expect("decode a"));
    }

    // Restore snapshot, advance along different tokens B, restore again, re-advance A -> bitwise identical!
    st.restore(&snap);
    for &tok in &tail_b {
        model.decode_step(&mut st, tok).expect("decode b");
    }
    st.restore(&snap);
    assert_eq!(st, snap);

    let mut logits_run2 = Vec::new();
    for &tok in &tail_a {
        logits_run2.push(model.decode_step(&mut st, tok).expect("decode a replay"));
    }

    for (a, b) in logits_run1.iter().zip(&logits_run2) {
        let a_bits: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        assert_eq!(a_bits, b_bits, "rollback replay must be bitwise identical");
    }
}

#[test]
fn mlx_affine_and_bf16_toy_packs_decode_cleanly() {
    let cfg = Qwen4Config::tiny_toy();
    let hf_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen hf");
    let (_hf_rep, hf_model) =
        TwinModel::load_dir(hf_pack.path(), &AdmitOpts::text_only()).expect("load hf");

    // 8-bit MLX-LM pack with lossless 8-bit PLE (same underlying weights from SEED).
    let mlx8_pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 8,
            group_size: 16,
            ple_bits: 8,
        },
        SEED,
    )
    .expect("gen mlx8");
    let (_mlx8_rep, mlx8_model) =
        TwinModel::load_dir(mlx8_pack.path(), &AdmitOpts::text_only()).expect("load mlx8");

    // 4-bit MLX-VLM mixed-bit pack with external lossless Q8 PLE.
    let mlx4_pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxVlmMixed {
            default_bits: 4,
            group_size: 16,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx4");
    let ext_dir = tempfile::TempDir::new().expect("ext dir");
    let ext_q8 = ext_dir.path().join("ple_ngram_q8.safetensors");
    write_external_ple_q8(&ext_q8, &cfg, SEED).expect("write ext q8");
    let mut opts = AdmitOpts::text_only();
    opts.ple_path = Some(ext_q8);
    let (_mlx4_rep, mlx4_model) = TwinModel::load_dir(mlx4_pack.path(), &opts).expect("load mlx4");

    let prompt = [7u32, 13, 21, 2, 34, 42, 55, 8, 16, 24, 32, 40];
    let mut st_hf = hf_model.new_state();
    let mut st_m8 = mlx8_model.new_state();
    let mut st_m4 = mlx4_model.new_state();

    let logits_hf = hf_model.prefill(&mut st_hf, &prompt).expect("hf prefill");
    let logits_m8 = mlx8_model
        .prefill(&mut st_m8, &prompt)
        .expect("mlx8 prefill");
    let logits_m4 = mlx4_model
        .prefill(&mut st_m4, &prompt)
        .expect("mlx4 prefill");

    // All logits must be finite and MLX-8bit must track BF16 closely.
    for t in 0..prompt.len() {
        assert!(logits_hf[t].iter().all(|v| v.is_finite()));
        assert!(logits_m8[t].iter().all(|v| v.is_finite()));
        assert!(logits_m4[t].iter().all(|v| v.is_finite()));
    }
    let last_hf = logits_hf.last().unwrap();
    let last_m8 = logits_m8.last().unwrap();
    let diff_8 = max_abs_diff(last_hf, last_m8);
    assert!(
        diff_8 < 0.15,
        "8-bit MLX affine should closely track BF16 logits, got max_abs={diff_8}"
    );

    // Also confirm MLX-4bit + external Q8 PLE prefill == incremental decode parity!
    let mut st_m4_dec = mlx4_model.new_state();
    let mut dec_m4 = Vec::with_capacity(prompt.len());
    for &tok in &prompt {
        dec_m4.push(mlx4_model.decode_step(&mut st_m4_dec, tok).expect("m4 dec"));
    }
    for t in 0..prompt.len() {
        assert!(max_abs_diff(&logits_m4[t], &dec_m4[t]) < 1e-4);
        assert_eq!(argmax(&logits_m4[t]), argmax(&dec_m4[t]));
    }
}
