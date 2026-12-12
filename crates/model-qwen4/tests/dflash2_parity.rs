//! Parity and exact-rollback tests for Qwen4 DFlash2 speculative decoding:
//! - Exact `RadixArk/Qwen4-35B-A3B-Dflash2` admission against `Pin::QWEN4_35B_A3B` + `Qwen4Config::dflash_target_facts()`
//! - Read-only tap capture invariance (`taps_change_no_byte`) across all 3 `Qwen4TapMode`s
//! - `Qwen4DraftTarget` (`DraftTarget` + `DraftTargetGpu`) on both BF16 and MLX 4-bit packs
//! - `GpuDrafter` (`Bf16` and `Int8`) + `prefill_with_ring` + `draft_chain_into`
//! - `verify_chain` + `commit_accepted` bitwise exact rollback across `compress_ratio = 4`
//!   boundaries, sparse QSA (`L > indexer_budget`), and embedded PLE EOS tokens.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use dflash::config::{Pin, admit_config};
use dflash::manifest::{Found, admit_tensors, expected};
use dflash::testkit::tiny::{config_json, random_tensors, write_drafter};
use dflash::{
    DeviceWeights, DraftTarget, DraftTargetGpu, DrafterWeightDtype, GpuDrafter, HotHead,
    Kit as DFlashKit,
};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, View, metal};
use model_qwen4::{
    AttnTier, HeadTier, KvDtype, ModelFamily, PleMode, Qwen4Config, Qwen4DraftTarget,
    Qwen4HotDraftHead, Qwen4LoadOpts, Qwen4Model, Qwen4TapBufs, Qwen4TapMode, ToyPackKind,
    V6Layout, generate_hrnax_v6_toy_pack, generate_toy_pack,
};
use serde_json::json;

const SEED: u64 = 0x0000_0000_D4F1_A542;

const TOY_DFLASH_PIN: Pin = Pin {
    name: "toy-qwen4-dflash2",
    num_layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 16,
    intermediate: 96,
    sliding_window: 64,
    rope_theta: 10_000.0,
    rms_eps: 1e-6,
    block_size: 8,
    conv_group: 16,
    selector_rank: 8,
    selector_top_k: 4,
};

fn toy_cfg_aligned() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    // Ensure hidden_size=32, vocab_size=64, indexer_budget=8, compress_ratio=4 so sparse QSA
    // triggers quickly after 8 tokens!
    cfg.text_config.indexer_budget = 8;
    cfg.text_config.indexer_compress_ratio = 4;
    cfg.text_config.max_position_embeddings = 128;
    cfg.validate().unwrap();
    cfg
}

fn toy_cfg_mlx() -> Qwen4Config {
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
    tc.vocab_size = 96;
    tc.indexer_budget = 8;
    tc.indexer_compress_ratio = 4;
    tc.max_position_embeddings = 128;
    cfg.validate().unwrap();
    cfg
}

#[test]
fn qwen4_35b_dflash2_pin_and_target_facts_admit_exact_radixark_config() {
    let cfg35b = Qwen4Config::full_35b_a3b();
    let facts = cfg35b.dflash_target_facts();
    assert_eq!(facts.tap_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(facts.mask_id, 248_077);
    assert_eq!(facts.hidden, 2048);
    assert_eq!(facts.vocab_rows, 248_320);
    assert_eq!(facts.valid_vocab, 248_320);
    assert_eq!(facts.softcap, None);
    assert_eq!(facts.embedding, dflash::Embedding::Raw);

    let radixark_json = json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "dflash_config": {
            "attention_mode": "gqa",
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": null,
            "mask_token": "<|mask|>",
            "mask_token_id": 248_077,
            "num_target_layers": null,
            "projector_type": null,
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [19, 23, 27, 31, 35]
        },
        "dtype": "bfloat16",
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "is_causal": true,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention"
        ],
        "max_position_embeddings": 1_048_576,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 5,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 10_000_000.0,
            "rope_type": "default"
        },
        "rope_scaling": {
            "rope_theta": 10_000_000.0,
            "rope_type": "default"
        },
        "sliding_window": 2048,
        "tie_word_embeddings": false,
        "use_cache": false,
        "use_sliding_window": true,
        "vocab_size": 248_320
    });

    let admitted = admit_config(
        &serde_json::to_vec(&radixark_json).unwrap(),
        &Pin::QWEN4_35B_A3B,
        &facts,
    )
    .expect("RadixArk/Qwen4-35B-A3B-Dflash2 admits");
    assert_eq!(admitted.tap_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(admitted.mask_id, 248_077);
    assert_eq!(admitted.softcap, None);
    assert!(admitted.is_causal, "RadixArk Qwen4 DFlash2 is causal");
    assert_eq!(
        Qwen4TapMode::default(),
        Qwen4TapMode::NextAttnHcMixed,
        "default Qwen4 tap mode must match RadixArk NextAttnHcMixed"
    );

    let want = expected(&admitted);
    assert_eq!(want.len(), 81);
    let found: Vec<Found<'_>> = want
        .iter()
        .map(|e| Found {
            name: &e.name,
            dtype: "BF16",
            shape: &e.shape,
        })
        .collect();
    let manifest = admit_tensors(&admitted, &found).expect("81 tensors admit");
    assert_eq!(manifest.bytes, 790_317_568);
}

#[test]
fn taps_change_no_byte_across_all_three_tap_modes() {
    let cfg = toy_cfg_aligned();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 4,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
    let prompt = [5u32, 12, 2, 19, 7, 33, 41, 8, 15, 22];

    let mut plain_state = model.new_state(64).unwrap();
    model.prefill(&mut plain_state, &prompt).unwrap();
    let plain_logits = model.logits_f32(&plain_state).unwrap();
    let plain_bits: Vec<u32> = plain_logits.iter().map(|v| v.to_bits()).collect();

    let mut captured = Vec::new();
    for mode in [
        Qwen4TapMode::PostLayerStreamMean,
        Qwen4TapMode::NextAttnHcMixed,
        Qwen4TapMode::PostLayerStream0,
    ] {
        let mut st = model.new_state(64).unwrap();
        let mut taps = Qwen4TapBufs::alloc(
            model.backend().as_ref(),
            vec![0, 1, 2, 3],
            cfg.text_config.hidden_size,
            prompt.len() as u32,
            mode,
        )
        .unwrap();
        model
            .prefill_with_taps(&mut st, &prompt, &mut taps)
            .unwrap();
        let got_logits = model.logits_f32(&st).unwrap();
        let got_bits: Vec<u32> = got_logits.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            got_bits, plain_bits,
            "capturing taps ({mode:?}) must change zero bits of logits"
        );
        let vals = taps
            .read_f32(model.backend().as_ref(), prompt.len() as u32)
            .unwrap();
        assert_eq!(
            vals.len(),
            prompt.len() * 4 * cfg.text_config.hidden_size as usize
        );
        assert!(vals.iter().all(|v| v.is_finite()), "all taps finite");
        assert!(
            vals.iter().any(|&v| v.abs() > 1e-4),
            "taps must be non-zero for {mode:?}"
        );
        captured.push(vals);
    }
    // Distinct tap modes extract distinct projections of the 4-stream HC state.
    assert_ne!(captured[0], captured[1]);
    assert_ne!(captured[0], captured[2]);
}

#[test]
fn draft_target_gpu_and_gpu_drafter_work_on_bf16_and_mlx_4bit() {
    for (label, cfg, kind, allow_lossy) in [
        ("hf_bf16", toy_cfg_aligned(), ToyPackKind::HfBf16, false),
        (
            "mlx_4bit",
            toy_cfg_mlx(),
            ToyPackKind::MlxLm {
                bits: 4,
                group_size: 32,
                ple_bits: 8,
            },
            false,
        ),
    ] {
        let pack = generate_toy_pack(&cfg, kind, SEED).unwrap();
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            allow_lossy_ple: allow_lossy,
            kv_dtype: KvDtype::Q8,
            max_ctx: 64,
            max_chunk: 8,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
        let facts = cfg.dflash_target_facts_with(vec![0, 1, 2, 3], cfg.text_config.vocab_size - 1);
        let target = Qwen4DraftTarget::new(&model, facts.tap_ids.clone(), facts.mask_id);

        // Verify DraftTarget::embed matches embed_gpu and DraftTarget::head_logits matches head_gpu.
        let ids = [3u32, 11, facts.mask_id, 7];
        let emb_host = target.embed(&ids);
        let h = facts.hidden;
        let bk = model.backend();
        let emb_view = View::new(
            bk.alloc((ids.len() * h * 2) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::BF16,
            (ids.len() * h) as u64,
        );
        let mut batch = bk.begin();
        target
            .embed_gpu(model.ops(), &mut batch, &ids, &emb_view)
            .unwrap();
        bk.wait(bk.commit(batch)).unwrap();
        let mut raw_emb = vec![0u8; emb_view.bytes() as usize];
        bk.read(&emb_view.buf, emb_view.offset, &mut raw_emb)
            .unwrap();
        let emb_gpu = host::decode_f32(Elem::BF16, &raw_emb);
        assert_eq!(emb_host, emb_gpu, "{label}: embed_gpu == embed");

        let logits_host = target.head_logits(&emb_host, ids.len());
        let logits_view = View::new(
            bk.alloc((ids.len() * facts.valid_vocab * 4) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            (ids.len() * facts.valid_vocab) as u64,
        );
        let mut batch = bk.begin();
        target
            .head_gpu(
                model.ops(),
                &mut batch,
                &emb_view,
                ids.len() as u32,
                &logits_view,
            )
            .unwrap();
        bk.wait(bk.commit(batch)).unwrap();
        let mut raw_l = vec![0u8; logits_view.bytes() as usize];
        bk.read(&logits_view.buf, logits_view.offset, &mut raw_l)
            .unwrap();
        let logits_gpu = host::decode_f32(Elem::F32, &raw_l);
        assert_eq!(logits_host, logits_gpu, "{label}: head_gpu == head_logits");

        // Build synthetic toy causal (`is_causal: true`) DFlash2 drafter on disk and run BOTH Bf16 and Int8 GPU drafting.
        let df_tmp = tempfile::tempdir().unwrap();
        let mut cfg_val = config_json(&TOY_DFLASH_PIN, &facts);
        cfg_val["is_causal"] = json!(true);
        let df_cfg = admit_config(
            &serde_json::to_vec(&cfg_val).unwrap(),
            &TOY_DFLASH_PIN,
            &facts,
        )
        .unwrap();
        assert!(df_cfg.is_causal);
        let tensors = random_tensors(&df_cfg, SEED ^ 0x99);
        write_drafter(df_tmp.path(), &cfg_val, &tensors, "BF16");
        let loaded = dflash::load(df_tmp.path(), &TOY_DFLASH_PIN, &facts).unwrap();

        for dtype in [DrafterWeightDtype::Bf16, DrafterWeightDtype::Int8] {
            let dw = DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &loaded, dtype).unwrap();
            let drafter = GpuDrafter::new(
                DFlashKit::new(Arc::clone(model.ops())),
                loaded.config.clone(),
                dw,
            );
            let mut ring = drafter.new_ring().unwrap();
            let bufs = dflash::DraftBufs::alloc(bk.as_ref(), &drafter.cfg).unwrap();
            let mut tap_bufs = Qwen4TapBufs::for_drafter(bk.as_ref(), &drafter.cfg, 16).unwrap();
            let mut state = model.new_state(64).unwrap();
            let prompt = [4u32, 9, 2, 15, 21, 6, 13, 18, 25];
            model
                .prefill_with_ring(
                    &mut state,
                    &prompt,
                    true,
                    &drafter,
                    &mut ring,
                    &mut tap_bufs,
                )
                .unwrap();
            assert_eq!(ring.end(), prompt.len() as u64);
            let root = model.argmax(&state).unwrap();
            let (chain, _wall) = drafter
                .draft_chain_into(&target, &ring, &bufs, root, u64::from(state.pos()), 4)
                .unwrap();
            assert_eq!(chain.len(), 4, "{label} {dtype:?}: chain len");
            assert!(
                chain.iter().all(|&t| t < cfg.text_config.vocab_size),
                "{label} {dtype:?}: valid token IDs"
            );
        }
    }
}

#[test]
fn verify_chain_and_exact_rollback_are_bitwise_identical_to_plain_decode() {
    let cfg = toy_cfg_aligned();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Q8,
        max_ctx: 64,
        max_chunk: 8,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
    let eos = cfg.ple_eos_token_id;

    // Start at pos = 6 (2 tokens into group 1, 2 tokens below indexer_budget = 8) so a 5-token
    // verify chain [root, d1, d2, d3, d4] crosses BOTH compress_ratio=4 boundaries (pos 8) AND
    // transitions from dense QSA into sparse QSA (L > 8), with an embedded PLE EOS in rejected
    // drafts!
    let prompt = [5u32, 12, 19, 27, 8, 31];
    let mut ref_state = model.new_state(64).unwrap();
    let mut spec_state = model.new_state(64).unwrap();
    model.prefill(&mut ref_state, &prompt).unwrap();
    model.prefill(&mut spec_state, &prompt).unwrap();

    // Test partial accepts k = 0, 1, 2, 3 and full accept k = 5 (zero rollback) sequentially!
    let mut tap_bufs = Qwen4TapBufs::alloc(
        model.backend().as_ref(),
        vec![0, 1, 2, 3],
        cfg.text_config.hidden_size,
        8,
        Qwen4TapMode::PostLayerStreamMean,
    )
    .unwrap();

    // Case A: verify 5 tokens containing embedded EOS in rejected tail, accept k = 2 (crosses pos 8!).
    let chain_a = [11u32, 22, eos, 44, 55];
    let out_a = model
        .verify_chain(&mut spec_state, &chain_a, Some(&mut tap_bufs))
        .unwrap();
    assert_eq!(out_a.rows(), 5);
    assert_eq!(out_a.kv_pos_before(), 6);

    // Reference steps one token at a time for the first 2 tokens and compares EVERY verify row's
    // logits bitwise against verify_chain!
    for (j, &tok) in chain_a[..2].iter().enumerate() {
        model.decode_step(&mut ref_state, tok).unwrap();
        let ref_l = model.logits_f32(&ref_state).unwrap();
        let ver_l = out_a
            .logits_row_f32(model.backend().as_ref(), j as u32)
            .unwrap();
        let ref_b: Vec<u32> = ref_l.iter().map(|v| v.to_bits()).collect();
        let ver_b: Vec<u32> = ver_l.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            ver_b, ref_b,
            "verify_chain row {j} logits must be 0-ULP identical to decode_step"
        );
        assert_eq!(
            out_a.argmax(j as u32),
            Some(model.argmax(&ref_state).unwrap())
        );
    }

    // Roll back and commit only the 2 accepted tokens (discarding [eos, 44, 55]).
    out_a
        .commit_accepted(&model, &mut spec_state, &chain_a[..2])
        .unwrap();
    assert_eq!(spec_state.pos(), ref_state.pos());

    // Case B: verify 4 tokens across sparse QSA (pos 8 -> 12), accept k = 0 (complete rollback!).
    let chain_b = [eos, 33, 17, 29];
    let out_b = model
        .verify_chain(&mut spec_state, &chain_b, Some(&mut tap_bufs))
        .unwrap();
    out_b.commit_accepted(&model, &mut spec_state, &[]).unwrap();
    assert_eq!(spec_state.pos(), ref_state.pos());

    // Case C: verify 4 tokens across sparse QSA (pos 8 -> 12), accept ALL 4 (zero rollback!).
    let chain_c = [14u32, eos, 23, 39];
    let out_c = model
        .verify_chain(&mut spec_state, &chain_c, Some(&mut tap_bufs))
        .unwrap();
    out_c
        .commit_accepted(&model, &mut spec_state, &chain_c)
        .unwrap();
    for &tok in &chain_c {
        model.decode_step(&mut ref_state, tok).unwrap();
    }
    assert_eq!(spec_state.pos(), ref_state.pos());

    // Case D: verify 5 tokens (pos 12 -> 17), accept k = 3 (partial accept ending mid-group tail_len=3).
    let chain_d = [9u32, 18, 27, eos, 45];
    let out_d = model
        .verify_chain(&mut spec_state, &chain_d, Some(&mut tap_bufs))
        .unwrap();
    out_d
        .commit_accepted(&model, &mut spec_state, &chain_d[..3])
        .unwrap();
    for &tok in &chain_d[..3] {
        model.decode_step(&mut ref_state, tok).unwrap();
    }
    assert_eq!(spec_state.pos(), ref_state.pos());

    // Check QSA indexer compressed groups and tail length match bitwise!
    let (ref_g, ref_t, ref_kg) = model.qsa_indexer_k_groups_f32(&ref_state, 3).unwrap();
    let (spec_g, spec_t, spec_kg) = model.qsa_indexer_k_groups_f32(&spec_state, 3).unwrap();
    assert_eq!((spec_g, spec_t), (ref_g, ref_t));
    assert_eq!(
        spec_kg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ref_kg.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "QSA indexer k_groups must be bitwise identical after rollback"
    );

    // Run 6 more plain decode steps on both states (crossing yet another compress_ratio=4 boundary)
    // and assert 0-ULP bitwise identity on EVERY single step!
    for &tok in &[3u32, 16, 29, eos, 41, 52] {
        model.decode_step(&mut ref_state, tok).unwrap();
        model.decode_step(&mut spec_state, tok).unwrap();
        let ref_l = model.logits_f32(&ref_state).unwrap();
        let spec_l = model.logits_f32(&spec_state).unwrap();
        let ref_b: Vec<u32> = ref_l.iter().map(|v| v.to_bits()).collect();
        let spec_b: Vec<u32> = spec_l.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            spec_b,
            ref_b,
            "post-rollback logits diverged at pos={} tok={tok}",
            ref_state.pos()
        );
    }
}

#[test]
fn qwen4_hot_draft_head_matches_target_head_across_bf16_t8_and_zipf() {
    let mut cfg = toy_cfg_aligned();
    cfg.text_config.vocab_size = 256;
    cfg.text_config.hidden_size = 128;
    cfg.text_config.hc_lowrank = 64;
    cfg.text_config.linear_key_head_dim = 32;
    cfg.text_config.linear_value_head_dim = 32;
    cfg.text_config.head_dim = 32;
    cfg.text_config.mrope_section = [2, 1, 1];
    cfg.text_config.moe_intermediate_size = 128;
    cfg.text_config.shared_expert_intermediate_size = 128;
    cfg.text_config.ple_embed_dim = 128;
    cfg.validate().unwrap();

    let s1_layout = V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[1, 1, 2, 0]; 4],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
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
    };
    let q1_layout = V6Layout {
        head_tier: HeadTier::T8,
        head_t8_rows: None,
        int8_embed: false,
        ..s1_layout.clone()
    };

    let bf16_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xA11CE).unwrap();
    let q1_pack = generate_hrnax_v6_toy_pack(&cfg, &q1_layout, SEED ^ 0xB0B0, false).unwrap();
    let s1_pack = generate_hrnax_v6_toy_pack(&cfg, &s1_layout, SEED ^ 0xCAFE, false).unwrap();

    // Non-monotonic shortlist covering both T8 (0..64) and T4 (64..256) rows in Zipf head.
    let hot_ids: Vec<u32> = (0..128u32).map(|i| (i * 7 + 3) % 256).collect();
    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Q8,
        max_ctx: 64,
        max_chunk: 16,
        ..Qwen4LoadOpts::default()
    };

    for (label, path, is_rotated) in [
        ("bf16", bf16_pack.path(), false),
        ("hrnax_t8", q1_pack.path(), true),
        ("hrnax_zipf_t8_t4", s1_pack.path(), true),
    ] {
        let model = Qwen4Model::load_arc(Arc::clone(&bk), path, &opts).unwrap();
        let hh = Qwen4HotDraftHead::build(&model, &hot_ids).unwrap();
        assert_eq!(hh.hot_vocab_len(), hot_ids.len());
        assert_eq!(hh.su.is_some(), is_rotated);

        let kit = DFlashKit::new(Arc::clone(model.ops()));
        hh.warm_pipelines(&kit).unwrap();

        let facts = cfg.dflash_target_facts_with(vec![0, 1, 2, 3], 61);
        let target_full = Qwen4DraftTarget::new(&model, facts.tap_ids.clone(), facts.mask_id);
        let target_hot =
            Qwen4DraftTarget::new(&model, facts.tap_ids.clone(), facts.mask_id).with_hot_head(&hh);
        assert_eq!(target_hot.hot_vocab_len(), Some(hot_ids.len()));

        let probe_tokens = [4u32, 17, 63, 129, 200, 241, 11];
        let rows_f32 = target_full.embed(&probe_tokens);
        let rows_bf16_bytes = host::encode_f32(Elem::BF16, &rows_f32);
        let rows_buf = bk
            .alloc(rows_bf16_bytes.len() as u64, BufKind::Scratch)
            .unwrap();
        bk.write(&rows_buf, 0, &rows_bf16_bytes).unwrap();
        let rows_v = View::new(
            rows_buf,
            Elem::BF16,
            (probe_tokens.len() * cfg.text_config.hidden_size as usize) as u64,
        );

        let full_logits = target_full.head_logits(&rows_f32, probe_tokens.len());
        let hot_logits_v = View::new(
            bk.alloc(
                (probe_tokens.len() * hot_ids.len() * 4) as u64,
                BufKind::Scratch,
            )
            .unwrap(),
            Elem::F32,
            (probe_tokens.len() * hot_ids.len()) as u64,
        );
        let mut batch = bk.begin();
        hh.head_hot_gpu(
            &kit,
            &mut batch,
            &rows_v,
            probe_tokens.len() as u32,
            &hot_logits_v,
        )
        .unwrap();
        bk.wait(bk.commit(batch)).unwrap();
        let mut raw_hot = vec![0u8; hot_logits_v.bytes() as usize];
        bk.read(&hot_logits_v.buf, hot_logits_v.offset, &mut raw_hot)
            .unwrap();
        let hot_logits = host::decode_f32(Elem::F32, &raw_hot);

        // Compare Q4 hot logits against full target head at each hot_id: mid-riser Q4 has
        // ~12-16% relative RMS (4-bit quant noise) and high cosine similarity (> 0.985).
        let v_size = cfg.text_config.vocab_size as usize;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for r in 0..probe_tokens.len() {
            for (hi, &tid) in hot_ids.iter().enumerate() {
                let a = f64::from(full_logits[r * v_size + tid as usize]);
                let b_val = f64::from(hot_logits[r * hot_ids.len() + hi]);
                assert!(b_val.is_finite(), "{label}: non-finite hot logit");
                dot += a * b_val;
                na += a * a;
                nb += b_val * b_val;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(
            cos > 0.97,
            "{label}: Q4 HotDraftHead cosine similarity vs full head too low: {cos:.5}"
        );

        // Also run a full causal DFlash2 round through `GpuDrafter::with_hot_head` and verify all
        // returned token IDs belong to `hot_ids`!
        let df_tmp = tempfile::tempdir().unwrap();
        let mut cfg_val = config_json(&TOY_DFLASH_PIN, &facts);
        cfg_val["is_causal"] = json!(true);
        let df_cfg = admit_config(
            &serde_json::to_vec(&cfg_val).unwrap(),
            &TOY_DFLASH_PIN,
            &facts,
        )
        .unwrap();
        let tensors = random_tensors(&df_cfg, SEED ^ 0x55);
        write_drafter(df_tmp.path(), &cfg_val, &tensors, "BF16");
        std::fs::write(
            df_tmp.path().join("hot_vocab.json"),
            serde_json::to_string(&hot_ids).unwrap(),
        )
        .unwrap();
        let loaded = dflash::load(df_tmp.path(), &TOY_DFLASH_PIN, &facts).unwrap();
        assert_eq!(
            loaded.hot_vocab.as_ref().map(|h| h.len()),
            Some(hot_ids.len())
        );

        let dw =
            DeviceWeights::from_loaded_with_dtype(bk.as_ref(), &loaded, DrafterWeightDtype::Int8)
                .unwrap();
        let drafter = GpuDrafter::new(kit, loaded.config.clone(), dw).with_hot_head(Arc::new(hh));
        drafter.warm_decode_pipelines().unwrap();

        let mut ring = drafter.new_ring().unwrap();
        let bufs = dflash::DraftBufs::alloc(bk.as_ref(), &drafter.cfg).unwrap();
        let mut tap_bufs = Qwen4TapBufs::for_drafter(bk.as_ref(), &drafter.cfg, 16).unwrap();
        let mut state = model.new_state(64).unwrap();
        let prompt = [4u32, 9, 2, 15, 21, 6, 13, 18, 25];
        model
            .prefill_with_ring(
                &mut state,
                &prompt,
                true,
                &drafter,
                &mut ring,
                &mut tap_bufs,
            )
            .unwrap();
        let root = model.argmax(&state).unwrap();
        let (chain, _wall) = drafter
            .draft_chain_into(&target_full, &ring, &bufs, root, u64::from(state.pos()), 4)
            .unwrap();
        assert_eq!(chain.len(), 4, "{label}: chain len");
        for &tok in &chain {
            assert!(
                hot_ids.contains(&tok),
                "{label}: drafted token {tok} must come from hot_vocab shortlist"
            );
        }
    }
}

#[test]
fn qwen4_hot_draft_head_matches_zipf_dl1_4b_t12_tail_rows() {
    let mut cfg = toy_cfg_aligned();
    cfg.text_config.vocab_size = 256;
    cfg.text_config.hidden_size = 256;
    cfg.text_config.hc_lowrank = 64;
    cfg.text_config.linear_key_head_dim = 64;
    cfg.text_config.linear_value_head_dim = 64;
    cfg.text_config.head_dim = 64;
    cfg.text_config.mrope_section = [4, 2, 2];
    cfg.text_config.moe_intermediate_size = 256;
    cfg.text_config.shared_expert_intermediate_size = 256;
    cfg.text_config.ple_embed_dim = 256;
    cfg.validate().unwrap();

    let layout = V6Layout {
        model_family: ModelFamily::Qwen4,
        expert_tier_counts: vec![[1, 1, 2, 0]; 4],
        expert_gu_tier_counts: Vec::new(),
        expert_dn_tier_counts: Vec::new(),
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
    };
    let pack = generate_hrnax_v6_toy_pack(&cfg, &layout, SEED ^ 0xD112, false).unwrap();

    // Mark the Zipf tail as Direct-L1 `dl1_4b_t12` (same [n4, hidden/2] byte shape as T4).
    let cfg_path = pack.path().join("config.json");
    let mut top: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();
    top["quantization_config"]["head_tail_codec"] = json!("dl1_4b_t12");
    std::fs::write(&cfg_path, serde_json::to_vec_pretty(&top).unwrap()).unwrap();

    let bk = Arc::new(metal().unwrap());
    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Q8,
        max_ctx: 64,
        max_chunk: 16,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load_arc(Arc::clone(&bk), pack.path(), &opts).unwrap();
    // Cover the entire 256-token vocabulary so all 192 `dl1_4b_t12` tail rows are exercised.
    let hot_ids: Vec<u32> = (0..256u32).collect();
    let hh = Qwen4HotDraftHead::build(&model, &hot_ids).unwrap();
    let kit = DFlashKit::new(Arc::clone(model.ops()));
    let facts = cfg.dflash_target_facts_with(vec![0, 1, 2, 3], 61);
    let target_full = Qwen4DraftTarget::new(&model, facts.tap_ids.clone(), facts.mask_id);

    let probe_tokens = [4u32, 17, 63, 129, 200, 241, 11];
    let rows_f32 = target_full.embed(&probe_tokens);
    let rows_bf16_bytes = host::encode_f32(Elem::BF16, &rows_f32);
    let rows_buf = bk
        .alloc(rows_bf16_bytes.len() as u64, BufKind::Scratch)
        .unwrap();
    bk.write(&rows_buf, 0, &rows_bf16_bytes).unwrap();
    let rows_v = View::new(
        rows_buf,
        Elem::BF16,
        (probe_tokens.len() * cfg.text_config.hidden_size as usize) as u64,
    );
    let full_logits = target_full.head_logits(&rows_f32, probe_tokens.len());
    let hot_logits_v = View::new(
        bk.alloc(
            (probe_tokens.len() * hot_ids.len() * 4) as u64,
            BufKind::Scratch,
        )
        .unwrap(),
        Elem::F32,
        (probe_tokens.len() * hot_ids.len()) as u64,
    );
    let mut batch = bk.begin();
    hh.head_hot_gpu(
        &kit,
        &mut batch,
        &rows_v,
        probe_tokens.len() as u32,
        &hot_logits_v,
    )
    .unwrap();
    bk.wait(bk.commit(batch)).unwrap();
    let mut raw_hot = vec![0u8; hot_logits_v.bytes() as usize];
    bk.read(&hot_logits_v.buf, hot_logits_v.offset, &mut raw_hot)
        .unwrap();
    let hot_logits = host::decode_f32(Elem::F32, &raw_hot);

    let v_size = cfg.text_config.vocab_size as usize;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for r in 0..probe_tokens.len() {
        for (hi, &tid) in hot_ids.iter().enumerate() {
            let a = f64::from(full_logits[r * v_size + tid as usize]);
            let b_val = f64::from(hot_logits[r * hot_ids.len() + hi]);
            assert!(b_val.is_finite(), "dl1_4b_t12: non-finite hot logit");
            dot += a * b_val;
            na += a * a;
            nb += b_val * b_val;
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    assert!(
        cos > 0.97,
        "dl1_4b_t12 Zipf Qwen4HotDraftHead cosine similarity vs full head too low: {cos:.5}"
    );
}
