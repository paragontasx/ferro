//! Wave Q6b Metal speed-pass parity and 0-ULP invariance tests at real-aligned Qwen4 geometry:
//! `hidden_size = 256` (`% 128 == 0`), `moe_intermediate_size = 128`, `linear_{k,v}_dim = 128`,
//! `head_dim = 256`, `16Q / 2KV` (`gqa = 8`), `indexer_head_dim = 128`.
//!
//! Exercises EVERY Q6b fast path on Metal silicon:
//! 1. `hrnax-kernels` BF16 vectorized `uint4` decode/verify + fused multi-proj + Metal 4 NAX prefill
//! 2. Vectorized `uint4` M=1 MoE, GPU-bucketed `CAP=8` verify MoE, and Metal 4 NAX `CAP=32` prefill MoE
//! 3. FlashDecoding Split-K KV-grouped dense & sparse QSA attention (FP16 & Q8)
//! 4. Coalesced `S[vh, dv, dk]` `float4` DeltaNet decode & TG-staged prefill
//! 5. Zero-full-replay DFlash2 `commit_accepted` with strict 0-ULP bitwise identity vs plain decode.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Elem, metal};
use model_qwen4::{
    AdmitOpts, KvDtype, PleMode, Qwen4Config, Qwen4LoadOpts, Qwen4Model, Qwen4TapBufs,
    Qwen4TapMode, ToyPackKind, TwinModel, argmax, generate_toy_pack, max_abs_diff,
};

const SEED: u64 = 0x0000_0000_006B_5EED;

/// Real-aligned compact Qwen4 config triggering every Q6b fast path (`% 128 == 0`, `head_dim = 256`,
/// `16Q/2KV`, `k_dim = v_dim = 128`, `indexer_budget = 16`, `compress_ratio = 4`).
fn aligned_q6b_cfg() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    cfg.ple_eos_token_id = 2;
    cfg.bos_token_id = 1;
    cfg.eos_token_ids = vec![2];
    let tc = &mut cfg.text_config;
    tc.vocab_size = 128;
    tc.hidden_size = 256;
    tc.hc_count = 4;
    tc.hc_lowrank = 128;
    tc.linear_num_key_heads = 2;
    tc.linear_num_value_heads = 4;
    tc.linear_key_head_dim = 128;
    tc.linear_value_head_dim = 128;
    tc.num_attention_heads = 16;
    tc.num_key_value_heads = 2;
    tc.head_dim = 256;
    tc.partial_rotary_factor = 0.25;
    tc.mrope_section = [11, 11, 10];
    tc.indexer_n_heads = 4;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 128;
    tc.indexer_compress_ratio = 4;
    tc.indexer_budget = 16;
    tc.num_experts = 16;
    tc.num_experts_per_tok = 4;
    tc.moe_intermediate_size = 128;
    tc.shared_expert_intermediate_size = 128;
    tc.ple_embed_dim = 128;
    tc.max_position_embeddings = 256;
    cfg.validate().unwrap();
    cfg
}

#[test]
fn q6b_aligned_bf16_nax_prefill_and_vec_decode_match_cpu_twin() {
    let cfg = aligned_q6b_cfg();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    let (_, twin) = TwinModel::load_dir(pack.path(), &AdmitOpts::default()).unwrap();

    // Prompt of 40 tokens > 16 triggers Metal 4 NAX prefill on dense linears AND NAX CAP=32
    // bucketed MoE prefill AND crosses `indexer_budget = 16` into sparse QSA!
    let prompt: Vec<u32> = (0..40).map(|i| ((i * 17 + 5) % 120) as u32).collect();
    let decode_toks = [7u32, 2, 43, 91, 19, 64];

    let mut twin_st = twin.new_state();
    let twin_prefill = twin.prefill(&mut twin_st, &prompt).unwrap().pop().unwrap();
    let mut twin_decodes = Vec::with_capacity(decode_toks.len());
    for &tok in &decode_toks {
        twin_decodes.push(twin.decode_step(&mut twin_st, tok).unwrap());
    }

    for kv_dtype in [KvDtype::Fp16, KvDtype::Q8] {
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            kv_dtype,
            max_ctx: 128,
            max_chunk: 40,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load_with_act_dtype(
            Arc::new(metal().unwrap()),
            pack.path(),
            &opts,
            false,
            Elem::F32,
        )
        .unwrap();
        let mut st = model.new_state(128).unwrap();
        model.prefill(&mut st, &prompt).unwrap();
        let got_prefill = model.logits_f32(&st).unwrap();
        let prefill_diff = max_abs_diff(&got_prefill, &twin_prefill);
        let max_mag = twin_prefill.iter().fold(1.0f32, |acc, &v| acc.max(v.abs()));
        eprintln!(
            "Q6B_ALIGNED {kv_dtype:?} prefill vs Twin: max_abs={prefill_diff:.4e} max_mag={max_mag:.2}"
        );
        if kv_dtype == KvDtype::Fp16 {
            assert!(
                prefill_diff < 5e-3,
                "aligned Fp16 NAX prefill max_abs {prefill_diff} >= 5e-3"
            );
            assert_eq!(
                argmax(&got_prefill),
                argmax(&twin_prefill),
                "aligned Fp16 NAX prefill argmax mismatch"
            );
        } else {
            // Compare Q8 NAX prefill (`chunk=40`) directly against Q8 single-token incremental
            // decode (`M=1` vec path) so Q8 KV quantization noise cancels out cleanly.
            let mut st_inc = model.new_state(128).unwrap();
            for &tok in &prompt {
                model.decode_step(&mut st_inc, tok).unwrap();
            }
            let inc_prefill = model.logits_f32(&st_inc).unwrap();
            let nax_vs_inc = max_abs_diff(&got_prefill, &inc_prefill);
            eprintln!("Q6B_ALIGNED Q8 NAX prefill vs Q8 M=1 inc: max_abs={nax_vs_inc:.4e}");
            assert!(
                nax_vs_inc < 5e-3,
                "aligned Q8 NAX prefill vs Q8 incremental max_abs {nax_vs_inc} >= 5e-3"
            );
            assert_eq!(
                argmax(&got_prefill),
                argmax(&inc_prefill),
                "aligned Q8 NAX prefill vs Q8 incremental argmax mismatch"
            );
        }

        for (step, &tok) in decode_toks.iter().enumerate() {
            model.decode_step(&mut st, tok).unwrap();
            let got = model.logits_f32(&st).unwrap();
            if kv_dtype == KvDtype::Fp16 {
                let diff = max_abs_diff(&got, &twin_decodes[step]);
                assert!(
                    diff < 5e-3,
                    "aligned Fp16 decode step {step} max_abs {diff} >= 5e-3"
                );
                assert_eq!(
                    argmax(&got),
                    argmax(&twin_decodes[step]),
                    "aligned Fp16 decode step {step} argmax mismatch"
                );
            }
        }
    }
}

#[test]
fn q6b_aligned_verify_chain_and_rollback_are_zero_ulp_identical_to_plain_decode() {
    let cfg = aligned_q6b_cfg();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xA5A5).unwrap();
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Q8,
        max_ctx: 128,
        max_chunk: 32,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
    let eos = cfg.ple_eos_token_id;

    // Prefill 18 tokens (> indexer_budget = 16, mid-group tail_len = 2) so BOTH dense-to-sparse
    // boundary and mid-group sparse QSA are active during verify!
    let prompt: Vec<u32> = (0..18).map(|i| ((i * 11 + 3) % 120) as u32).collect();
    let mut ref_st = model.new_state(128).unwrap();
    let mut spec_st = model.new_state(128).unwrap();
    model.prefill(&mut ref_st, &prompt).unwrap();
    model.prefill(&mut spec_st, &prompt).unwrap();

    let mut taps = Qwen4TapBufs::alloc(
        model.backend().as_ref(),
        vec![0, 1, 2, 3],
        cfg.text_config.hidden_size,
        8,
        Qwen4TapMode::NextAttnHcMixed,
    )
    .unwrap();

    // 8-token chain (max DFlash2 width!) exercising M=1 vs M=8 0-ULP invariance across hrnax
    // multi-proj, bucketed CAP=8 MoE, coalesced DeltaNet, and sparse QSA!
    let chain = [13u32, 27, eos, 41, 55, 69, 83, 97];
    let out = model
        .verify_chain(&mut spec_st, &chain, Some(&mut taps))
        .unwrap();
    assert_eq!(out.rows(), 8);

    // Partial accept k = 3 (crosses compress_ratio=4 group boundary at pos 20, discards embedded EOS
    // at index 2? Wait: index 2 is eos, kept! Let's also test k = 2 discarding EOS below).
    for (j, &tok) in chain[..3].iter().enumerate() {
        model.decode_step(&mut ref_st, tok).unwrap();
        let ref_bits: Vec<u32> = model
            .logits_f32(&ref_st)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let ver_bits: Vec<u32> = out
            .logits_row_f32(model.backend().as_ref(), j as u32)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            ver_bits, ref_bits,
            "aligned verify_chain row {j} must be 0-ULP identical to plain decode_step"
        );
    }

    out.commit_accepted(&model, &mut spec_st, &chain[..3])
        .unwrap();
    assert_eq!(spec_st.pos(), ref_st.pos());
    assert_eq!(
        model
            .logits_f32(&spec_st)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        model
            .logits_f32(&ref_st)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>(),
        "post-fast-commit state.logits must be 0-ULP identical to plain decode"
    );
    assert_eq!(
        model.argmax(&spec_st).unwrap(),
        model.argmax(&ref_st).unwrap(),
        "post-fast-commit cached argmax must match plain decode"
    );

    // Partial accept k = 2 discarding an embedded EOS at index 2, then k = 0, then full accept k = 4.
    let chain2 = [15u32, 29, eos, 44, 58, 72];
    let out2 = model
        .verify_chain(&mut spec_st, &chain2, Some(&mut taps))
        .unwrap();
    out2.commit_accepted(&model, &mut spec_st, &chain2[..2])
        .unwrap();
    for &tok in &chain2[..2] {
        model.decode_step(&mut ref_st, tok).unwrap();
    }

    let chain3 = [eos, 11, 22, 33];
    let out3 = model
        .verify_chain(&mut spec_st, &chain3, Some(&mut taps))
        .unwrap();
    out3.commit_accepted(&model, &mut spec_st, &[]).unwrap();

    let chain4 = [5u32, 16, 27, 38];
    let out4 = model
        .verify_chain(&mut spec_st, &chain4, Some(&mut taps))
        .unwrap();
    out4.commit_accepted(&model, &mut spec_st, &chain4).unwrap();
    for &tok in &chain4 {
        model.decode_step(&mut ref_st, tok).unwrap();
    }

    // 6 post-rollback plain decode steps must stay 0-ULP bitwise identical!
    for &tok in &[9u32, 21, eos, 34, 48, 62] {
        model.decode_step(&mut ref_st, tok).unwrap();
        model.decode_step(&mut spec_st, tok).unwrap();
        let ref_bits: Vec<u32> = model
            .logits_f32(&ref_st)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let spec_bits: Vec<u32> = model
            .logits_f32(&spec_st)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            spec_bits,
            ref_bits,
            "aligned post-rollback logits diverged at pos={} tok={tok}",
            ref_st.pos()
        );
    }
}

#[test]
fn q6b_flash_decoding_multi_split_k_matches_twin_and_is_zero_ulp_across_128_boundary() {
    // Configure indexer_budget = 256 so dense and sparse both cross multiple SPLIT_BLK=128 splits
    // (L = 126..134 dense crosses 1 -> 2 splits; L = 290 sparse has 256+ tokens = 3 splits!).
    let mut cfg = aligned_q6b_cfg();
    cfg.text_config.indexer_budget = 256;
    cfg.text_config.max_position_embeddings = 512;
    cfg.validate().unwrap();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x1234).unwrap();
    let (_, twin) = TwinModel::load_dir(pack.path(), &AdmitOpts::default()).unwrap();

    // 1. Dense crossing the exact L = 128 split boundary during an 8-token verify chain!
    let prefix_125: Vec<u32> = (0..125).map(|i| ((i * 13 + 7) % 120) as u32).collect();
    let cross_chain = [11u32, 22, 33, 44, 55, 66, 77, 88];
    let opts_f16 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 512,
        max_chunk: 128,
        ..Qwen4LoadOpts::default()
    };
    let model_f16 = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().unwrap()),
        pack.path(),
        &opts_f16,
        false,
        Elem::F32,
    )
    .unwrap();

    let mut ref_st = model_f16.new_state(512).unwrap();
    let mut spec_st = model_f16.new_state(512).unwrap();
    model_f16.prefill(&mut ref_st, &prefix_125).unwrap();
    model_f16.prefill(&mut spec_st, &prefix_125).unwrap();

    let out = model_f16
        .verify_chain(&mut spec_st, &cross_chain, None)
        .unwrap();
    for (j, &tok) in cross_chain.iter().enumerate() {
        model_f16.decode_step(&mut ref_st, tok).unwrap();
        let ref_bits: Vec<u32> = model_f16
            .logits_f32(&ref_st)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let ver_bits: Vec<u32> = out
            .logits_row_f32(model_f16.backend().as_ref(), j as u32)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            ver_bits,
            ref_bits,
            "multi-split FlashDecoding row {j} (pos={}) must be 0-ULP identical across 128-token split boundary",
            125 + j
        );
    }

    // 2. Sparse regime L = 290 > 256 (3 FlashDecoding splits per KV head) matches FP32 TwinModel!
    let prompt_290: Vec<u32> = (0..290).map(|i| ((i * 19 + 5) % 120) as u32).collect();
    let mut twin_st = twin.new_state();
    let twin_290 = twin
        .prefill(&mut twin_st, &prompt_290)
        .unwrap()
        .pop()
        .unwrap();
    let twin_291 = twin.decode_step(&mut twin_st, 42).unwrap();

    let mut st_f16 = model_f16.new_state(512).unwrap();
    model_f16.prefill(&mut st_f16, &prompt_290).unwrap();
    let got_290 = model_f16.logits_f32(&st_f16).unwrap();
    let diff_290 = max_abs_diff(&got_290, &twin_290);
    assert!(
        diff_290 < 5e-3,
        "sparse 3-split FP16 prefill (L=290) max_abs={diff_290:.4e} >= 5e-3"
    );
    assert_eq!(argmax(&got_290), argmax(&twin_290));

    model_f16.decode_step(&mut st_f16, 42).unwrap();
    let got_291 = model_f16.logits_f32(&st_f16).unwrap();
    let diff_291 = max_abs_diff(&got_291, &twin_291);
    assert!(
        diff_291 < 5e-3,
        "sparse 3-split FP16 decode (L=291) max_abs={diff_291:.4e} >= 5e-3"
    );
    assert_eq!(argmax(&got_291), argmax(&twin_291));

    // 3. Same 3-split sparse regime on Q8 KV: verify 0-ULP verify_chain(M=8) == decode_step(M=1)!
    let opts_q8 = Qwen4LoadOpts {
        kv_dtype: KvDtype::Q8,
        ..opts_f16
    };
    let model_q8 = Qwen4Model::load(metal().unwrap(), pack.path(), &opts_q8).unwrap();
    let mut ref_q8 = model_q8.new_state(512).unwrap();
    let mut spec_q8 = model_q8.new_state(512).unwrap();
    model_q8.prefill(&mut ref_q8, &prompt_290).unwrap();
    model_q8.prefill(&mut spec_q8, &prompt_290).unwrap();
    let out_q8 = model_q8
        .verify_chain(&mut spec_q8, &cross_chain, None)
        .unwrap();
    for (j, &tok) in cross_chain.iter().enumerate() {
        model_q8.decode_step(&mut ref_q8, tok).unwrap();
        let ref_bits: Vec<u32> = model_q8
            .logits_f32(&ref_q8)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let ver_bits: Vec<u32> = out_q8
            .logits_row_f32(model_q8.backend().as_ref(), j as u32)
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            ver_bits, ref_bits,
            "sparse 3-split Q8 FlashDecoding row {j} must be 0-ULP identical to plain decode"
        );
    }
}
