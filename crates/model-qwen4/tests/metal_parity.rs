//! End-to-end Metal GPU parity tests for `model-qwen4`:
//! 1. BF16 toy pack (4L: PLE + DeltaNet + QSA + MoE + 4-stream HC): Metal prefill & incremental
//!    decode vs FP32 `TwinModel` (`max_abs < 5e-3`, `100%` greedy argmax match across embedded EOS
//!    and multi-chunk prefill spanning the 9-frame PLE dilated conv window).
//! 2. MLX 8-bit (`mlx-lm`) and MLX 4-bit mixed (`mlx-vlm` 4/6/8-bit + BF16 routers) with external
//!    lossless Q8 PLE: BOTH `PleMode::Mmap` (`0 GiB` GPU wired) and `PleMode::Resident` vs
//!    `TwinModel` (`max_abs < 1e-2`, `100%` argmax match, `Mmap == Resident` bitwise).
//! 3. QSA KV cache dtypes: `KvDtype::Fp16` vs `KvDtype::Q8` (`max_abs < 2e-2`, `100%` argmax match).
//! 4. Recurrent snapshot/restore rollback and `reset_state` on Metal: bitwise-identical logits.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Elem, metal};
use model_qwen4::{
    AdmitOpts, KvDtype, PleFormat, PleMode, Qwen4Config, Qwen4Error, Qwen4LoadOpts, Qwen4Model,
    ToyPackKind, TwinModel, WeightFormat, argmax, generate_toy_pack, max_abs_diff,
    write_external_ple_q8,
};

const SEED: u64 = 0x0000_0000_C0DE_435B;

/// Builds a compact 4-layer config with `group_size = 32`-aligned inner dimensions so ALL
/// projections (including `embed_tokens`, `lm_head`, `input_mix_weight_up`, `out_proj`, `o_proj`,
/// and split MoE `gate/up/down`) run natively through `ops::q_affine` on Metal, and with
/// `indexer_budget = 64` so dense QSA matches `TwinModel` across 14+ tokens (crossing PLE's 9-frame
/// dilated conv window).
fn toy_q32_config() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    let tc = &mut cfg.text_config;
    tc.hidden_size = 64;
    tc.hc_lowrank = 32;
    tc.linear_key_head_dim = 16;
    tc.linear_value_head_dim = 16;
    tc.head_dim = 32;
    tc.mrope_section = [2, 1, 1];
    tc.moe_intermediate_size = 32;
    tc.shared_expert_intermediate_size = 32;
    tc.ple_embed_dim = 64;
    tc.indexer_budget = 64;
    cfg.validate().expect("toy_q32_config valid");
    cfg
}

#[test]
fn metal_bf16_prefill_and_decode_match_cpu_twin() {
    let mut cfg = Qwen4Config::tiny_toy();
    cfg.text_config.indexer_budget = 64;
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen hf bf16");

    let (_rep, twin) =
        TwinModel::load_dir(pack.path(), &AdmitOpts::text_only()).expect("load twin");
    let backend = metal().expect("metal backend");
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 5, // exercises multi-chunk prefill!
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let model =
        Qwen4Model::load_with_act_dtype(Arc::new(backend), pack.path(), &opts, false, Elem::F32)
            .expect("load metal bf16");

    // 13-token sequence with embedded EOS (id = 2) and > 9 tokens so every PLE dilated conv tap fires.
    let seq = [5u32, 12, 2, 19, 31, 7, 44, 18, 2, 29, 53, 11, 37];

    // 1. Twin reference across all steps.
    let mut twin_st = twin.new_state();
    let twin_logits = twin.prefill(&mut twin_st, &seq).expect("twin prefill");

    // 2. Metal incremental decode_step token by token.
    let mut gpu_dec_st = model.new_state(64).expect("new state");
    let mut max_err_decode = 0.0f32;
    for (t, &tok) in seq.iter().enumerate() {
        model
            .decode_step(&mut gpu_dec_st, tok)
            .expect("metal decode_step");
        let gpu_l = model.logits_f32(&gpu_dec_st).expect("logits_f32");
        let gpu_top = model.argmax(&gpu_dec_st).expect("gpu argmax");
        let twin_top = argmax(&twin_logits[t]) as u32;
        assert_eq!(
            gpu_top, twin_top,
            "BF16 decode argmax mismatch at step {t}: gpu={gpu_top} twin={twin_top}"
        );
        let diff = max_abs_diff(&gpu_l, &twin_logits[t]);
        max_err_decode = max_err_decode.max(diff);
    }
    assert!(
        max_err_decode < 5e-3,
        "BF16 Metal decode vs Twin max_abs={max_err_decode:.3e} >= 5e-3"
    );

    // 3. Metal chunked prefill (first 9 tokens in chunks of 5, then 4 decode steps).
    let mut gpu_pre_st = model.new_state(64).expect("new prefill state");
    model
        .prefill(&mut gpu_pre_st, &seq[..9])
        .expect("metal prefill");
    let pre_l8 = model.logits_f32(&gpu_pre_st).expect("prefill logits");
    let diff_pre8 = max_abs_diff(&pre_l8, &twin_logits[8]);
    assert_eq!(
        model.argmax(&gpu_pre_st).expect("prefill argmax"),
        argmax(&twin_logits[8]) as u32
    );
    let mut max_err_prefill = diff_pre8;
    for (offset, &tok) in seq[9..].iter().enumerate() {
        let t = 9 + offset;
        model
            .decode_step(&mut gpu_pre_st, tok)
            .expect("post-prefill decode");
        let gpu_l = model.logits_f32(&gpu_pre_st).expect("logits");
        assert_eq!(
            model.argmax(&gpu_pre_st).expect("argmax"),
            argmax(&twin_logits[t]) as u32
        );
        max_err_prefill = max_err_prefill.max(max_abs_diff(&gpu_l, &twin_logits[t]));
    }
    assert!(
        max_err_prefill < 5e-3,
        "BF16 Metal prefill+decode vs Twin max_abs={max_err_prefill:.3e} >= 5e-3"
    );

    // 4. Full-sequence prefill vs incremental decode on Metal.
    let mut gpu_full_st = model.new_state(64).expect("new full state");
    model.prefill(&mut gpu_full_st, &seq).expect("full prefill");
    let full_last = model.logits_f32(&gpu_full_st).expect("full logits");
    let dec_last = model.logits_f32(&gpu_dec_st).expect("dec logits");
    let pre_vs_dec = max_abs_diff(&full_last, &dec_last);
    assert!(
        pre_vs_dec < 2e-3,
        "BF16 Metal full-prefill vs decode max_abs={pre_vs_dec:.3e}"
    );
    assert_eq!(
        model.argmax(&gpu_full_st).expect("full argmax"),
        argmax(twin_logits.last().unwrap()) as u32
    );

    println!(
        "METAL_PARITY_BF16: decode_max_abs={max_err_decode:.3e} prefill_max_abs={max_err_prefill:.3e} gpu_pre_vs_dec={pre_vs_dec:.3e}"
    );
}

#[test]
fn metal_mlx_8bit_and_4bit_mixed_with_mmap_and_resident_ple() {
    let cfg = toy_q32_config();
    let seq = [7u32, 13, 21, 2, 34, 42, 55, 8, 16, 24, 32, 40];

    // --- Case A: MLX 8-bit (`mlx-lm`, group_size=32) with lossless 8-bit bundled PLE ---
    let mlx8_pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 8,
            group_size: 32,
            ple_bits: 8,
        },
        SEED,
    )
    .expect("gen mlx8");
    let (_rep8, twin8) =
        TwinModel::load_dir(mlx8_pack.path(), &AdmitOpts::text_only()).expect("twin8");
    let mut t8_st = twin8.new_state();
    let t8_logits = twin8.prefill(&mut t8_st, &seq).expect("twin8 prefill");

    let mut max_err_mlx8 = 0.0f32;
    let mut mmap_last_8 = Vec::new();
    let mut res_last_8 = Vec::new();
    for mode in [PleMode::Mmap, PleMode::Resident] {
        let backend = metal().expect("metal");
        let opts = Qwen4LoadOpts {
            ple_mode: mode,
            ple_path: None,
            allow_lossy_ple: false,
            kv_dtype: KvDtype::Fp16,
            max_ctx: 64,
            max_chunk: 6,
            exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
        };
        let model = Qwen4Model::load_with_act_dtype(
            Arc::new(backend),
            mlx8_pack.path(),
            &opts,
            false,
            Elem::F32,
        )
        .expect("load mlx8 metal");
        let mut st = model.new_state(64).expect("state");
        model.prefill(&mut st, &seq[..8]).expect("mlx8 prefill");
        let mut last = Vec::new();
        for (off, &tok) in seq[8..].iter().enumerate() {
            let pos = 8 + off;
            model.decode_step(&mut st, tok).expect("mlx8 decode");
            let gl = model.logits_f32(&st).expect("logits");
            assert_eq!(
                model.argmax(&st).expect("argmax"),
                argmax(&t8_logits[pos]) as u32,
                "MLX 8-bit ({mode:?}) argmax mismatch at pos {pos}"
            );
            max_err_mlx8 = max_err_mlx8.max(max_abs_diff(&gl, &t8_logits[pos]));
            last = gl;
        }
        match mode {
            PleMode::Mmap => mmap_last_8 = last,
            PleMode::Resident => res_last_8 = last,
        }
    }
    assert!(
        max_err_mlx8 < 1e-2,
        "MLX 8-bit Metal vs Twin max_abs={max_err_mlx8:.3e} >= 1e-2"
    );
    assert_eq!(
        mmap_last_8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        res_last_8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "PleMode::Mmap and PleMode::Resident must be bitwise identical on MLX 8-bit"
    );

    // --- Case B: MLX 4-bit mixed (`mlx-vlm` 4/6/8-bit + BF16 routers) + external lossless Q8 PLE ---
    let mlx4_pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxVlmMixed {
            default_bits: 4,
            group_size: 32,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx4 mixed");
    let ext_dir = tempfile::TempDir::new().expect("ext dir");
    let ext_q8 = ext_dir.path().join("ple_ngram_q8.safetensors");
    write_external_ple_q8(&ext_q8, &cfg, SEED).expect("write ext q8");

    let mut twin_opts = AdmitOpts::text_only();
    twin_opts.ple_path = Some(ext_q8.clone());
    let (_rep4, twin4) = TwinModel::load_dir(mlx4_pack.path(), &twin_opts).expect("twin4 + ext q8");
    let mut t4_st = twin4.new_state();
    let t4_logits = twin4.prefill(&mut t4_st, &seq).expect("twin4 prefill");

    let mut max_err_mlx4 = 0.0f32;
    let mut mmap_last_4 = Vec::new();
    let mut res_last_4 = Vec::new();
    for mode in [PleMode::Mmap, PleMode::Resident] {
        let backend = metal().expect("metal");
        let opts = Qwen4LoadOpts {
            ple_mode: mode,
            ple_path: Some(ext_q8.clone()),
            allow_lossy_ple: false,
            kv_dtype: KvDtype::Fp16,
            max_ctx: 64,
            max_chunk: 7,
            exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
        };
        let model = Qwen4Model::load_with_act_dtype(
            Arc::new(backend),
            mlx4_pack.path(),
            &opts,
            false,
            Elem::F32,
        )
        .expect("load mlx4 metal");
        let mut st = model.new_state(64).expect("state");
        model.prefill(&mut st, &seq[..7]).expect("mlx4 prefill");
        let mut last = Vec::new();
        for (off, &tok) in seq[7..].iter().enumerate() {
            let pos = 7 + off;
            model.decode_step(&mut st, tok).expect("mlx4 decode");
            let gl = model.logits_f32(&st).expect("logits");
            assert_eq!(
                model.argmax(&st).expect("argmax"),
                argmax(&t4_logits[pos]) as u32,
                "MLX 4-bit mixed ({mode:?}) argmax mismatch at pos {pos}"
            );
            max_err_mlx4 = max_err_mlx4.max(max_abs_diff(&gl, &t4_logits[pos]));
            last = gl;
        }
        match mode {
            PleMode::Mmap => mmap_last_4 = last,
            PleMode::Resident => res_last_4 = last,
        }
    }
    assert!(
        max_err_mlx4 < 1e-2,
        "MLX 4-bit mixed Metal vs Twin max_abs={max_err_mlx4:.3e} >= 1e-2"
    );
    assert_eq!(
        mmap_last_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        res_last_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "PleMode::Mmap and PleMode::Resident must be bitwise identical on external Q8 PLE"
    );

    println!(
        "METAL_PARITY_MLX: mlx8_max_abs={max_err_mlx8:.3e} mlx4_mixed_ext_q8_max_abs={max_err_mlx4:.3e}"
    );
}

#[test]
fn metal_kv_dtype_q8_matches_fp16() {
    let cfg = toy_q32_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen hf bf16");
    let seq = [4u32, 11, 22, 2, 33, 44, 55, 6, 17, 28, 39, 50];

    let opts_f16 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 8,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let opts_q8 = Qwen4LoadOpts {
        kv_dtype: KvDtype::Q8,
        ..opts_f16.clone()
    };

    let m_f16 = Qwen4Model::load(metal().expect("metal"), pack.path(), &opts_f16).expect("f16");
    let m_q8 = Qwen4Model::load(metal().expect("metal"), pack.path(), &opts_q8).expect("q8");

    let mut st_f16 = m_f16.new_state(64).expect("st_f16");
    let mut st_q8 = m_q8.new_state(64).expect("st_q8");

    m_f16.prefill(&mut st_f16, &seq[..8]).expect("prefill f16");
    m_q8.prefill(&mut st_q8, &seq[..8]).expect("prefill q8");

    let mut max_diff = max_abs_diff(
        &m_f16.logits_f32(&st_f16).unwrap(),
        &m_q8.logits_f32(&st_q8).unwrap(),
    );
    assert_eq!(
        m_f16.argmax(&st_f16).unwrap(),
        m_q8.argmax(&st_q8).unwrap(),
        "Q8 vs FP16 KV argmax mismatch after prefill"
    );

    for (off, &tok) in seq[8..].iter().enumerate() {
        m_f16.decode_step(&mut st_f16, tok).expect("dec f16");
        m_q8.decode_step(&mut st_q8, tok).expect("dec q8");
        let lf = m_f16.logits_f32(&st_f16).unwrap();
        let lq = m_q8.logits_f32(&st_q8).unwrap();
        let diff = max_abs_diff(&lf, &lq);
        max_diff = max_diff.max(diff);
        assert_eq!(
            m_f16.argmax(&st_f16).unwrap(),
            m_q8.argmax(&st_q8).unwrap(),
            "Q8 vs FP16 KV argmax mismatch at decode step {off}"
        );
    }

    assert!(
        max_diff < 2e-2,
        "Q8 KV vs FP16 KV max_abs={max_diff:.3e} >= 2e-2"
    );
    println!("METAL_PARITY_KV_Q8: q8_vs_f16_max_abs={max_diff:.3e}");
}

#[test]
fn metal_snapshot_restore_and_reset_are_bitwise_identical() {
    let mut cfg = Qwen4Config::tiny_toy();
    cfg.text_config.indexer_budget = 64;
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen toy");

    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Q8,
        max_ctx: 64,
        max_chunk: 16,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let model = Qwen4Model::load(metal().expect("metal"), pack.path(), &opts).expect("load metal");

    let prefix = [3u32, 8, 15, 22, 29];
    let tail_a = [36u32, 43, 50, 57];
    let tail_b = [11u32, 18, 25, 32];

    let mut st = model.new_state(64).expect("new state");
    model.prefill(&mut st, &prefix).expect("prefill prefix");
    assert_eq!(st.seq_len(), 5);
    let snap = model.snapshot_recurrent(&st).expect("snapshot");

    // Advance 4 tokens along branch A.
    let mut run1 = Vec::with_capacity(tail_a.len());
    for &tok in &tail_a {
        model.decode_step(&mut st, tok).expect("decode a");
        run1.push(model.logits_f32(&st).expect("logits a"));
    }
    assert_eq!(st.seq_len(), 9);

    // Restore to kv_pos = 5, advance along divergent branch B, restore again, re-advance A.
    model
        .restore_recurrent(&mut st, &snap, 5)
        .expect("restore before b");
    assert_eq!(st.seq_len(), 5);
    for &tok in &tail_b {
        model.decode_step(&mut st, tok).expect("decode b");
    }

    model
        .restore_recurrent(&mut st, &snap, 5)
        .expect("restore before replay a");
    let mut run2 = Vec::with_capacity(tail_a.len());
    for &tok in &tail_a {
        model.decode_step(&mut st, tok).expect("replay a");
        run2.push(model.logits_f32(&st).expect("logits replay a"));
    }

    for (i, (a, b)) in run1.iter().zip(&run2).enumerate() {
        let a_bits: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
        let b_bits: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            a_bits, b_bits,
            "Metal rollback replay step {i} must be bitwise identical"
        );
    }

    // Verify reset_state produces bitwise-identical output to a fresh state.
    model.reset_state(&mut st).expect("reset_state");
    assert_eq!(st.seq_len(), 0);
    model.prefill(&mut st, &prefix).expect("re-prefill");
    let after_reset = model.logits_f32(&st).expect("after reset logits");

    let mut fresh = model.new_state(64).expect("fresh state");
    model.prefill(&mut fresh, &prefix).expect("fresh prefill");
    let from_fresh = model.logits_f32(&fresh).expect("fresh logits");
    assert_eq!(
        after_reset.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        from_fresh.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "reset_state must match fresh state bitwise"
    );
}

#[test]
fn metal_mlx_6bit_g64_and_lossy_ple_policy() {
    let mut cfg = toy_q32_config();
    let tc = &mut cfg.text_config;
    tc.hc_lowrank = 64;
    tc.moe_intermediate_size = 64;
    tc.shared_expert_intermediate_size = 64;
    tc.linear_key_head_dim = 32;
    tc.linear_value_head_dim = 32;
    tc.head_dim = 64;
    tc.mrope_section = [3, 3, 2]; // 2 * 8 = 16 == 64 * 0.25
    cfg.validate().expect("q64 config valid");

    // 6-bit MLX-LM g64 with lossless 8-bit PLE (all linear & MoE weights use g64).
    let pack_6b = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 6,
            group_size: 64,
            ple_bits: 8,
        },
        SEED,
    )
    .expect("gen mlx 6bit g64");

    let (_rep, twin) =
        TwinModel::load_dir(pack_6b.path(), &AdmitOpts::text_only()).expect("twin 6b");
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 8,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let model = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        pack_6b.path(),
        &opts,
        false,
        Elem::F32,
    )
    .expect("load metal 6bit g64");
    assert_eq!(
        model.admission().weight_format,
        WeightFormat::MlxAffine {
            bits: 6,
            group_size: 64
        }
    );
    assert_eq!(model.admission().ple_format, PleFormat::Q8);

    let seq = [3u32, 9, 15, 2, 27, 33, 45, 51, 6, 18];
    let mut t_st = twin.new_state();
    let t_logits = twin.prefill(&mut t_st, &seq).expect("twin 6b prefill");
    let mut g_st = model.new_state(64).expect("gpu state");
    model.prefill(&mut g_st, &seq).expect("gpu 6b prefill");
    let g_last = model.logits_f32(&g_st).expect("gpu logits");
    let diff = max_abs_diff(&g_last, t_logits.last().unwrap());
    assert!(diff < 1e-2, "MLX 6-bit g64 max_abs={diff:.3e} >= 1e-2");
    assert_eq!(
        model.argmax(&g_st).expect("argmax"),
        argmax(t_logits.last().unwrap()) as u32
    );
    println!("METAL_PARITY_MLX6_G64: max_abs={diff:.3e}");

    // Lossy 4-bit PLE refused by Qwen4Model::load by default, accepted with allow_lossy_ple=true.
    let pack_lossy = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 4,
            group_size: 64,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen lossy");
    let err = Qwen4Model::load(metal().expect("metal"), pack_lossy.path(), &opts)
        .err()
        .expect("lossy 4-bit PLE must be refused");
    assert!(matches!(err, Qwen4Error::LossyPleRefused { bits: 4, .. }));

    let mut allow_opts = opts;
    allow_opts.allow_lossy_ple = true;
    let m_allow = Qwen4Model::load(metal().expect("metal"), pack_lossy.path(), &allow_opts)
        .expect("lossy 4-bit PLE allowed with opt-in");
    assert_eq!(m_allow.admission().ple_format, PleFormat::LossyQ4);
    let mut st = m_allow.new_state(32).expect("state");
    m_allow.decode_step(&mut st, 5).expect("decode lossy");
    assert!(
        m_allow
            .logits_f32(&st)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}
