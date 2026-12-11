//! Bitwise 0-ULP parity tests for Qwen4 multi-branch speculative tree verification
//! (`verify_tree` / `commit_accepted_path`) across:
//! - Both `KvDtype::Q8` and `KvDtype::Fp16`
//! - Both dense (`L <= indexer_budget`, including Split-K `SPLIT_BLK = 128`) and sparse
//!   (`L > indexer_budget`, including `VEC4` compressed indexer group scoring)
//! - Contiguous spine commits (`[0, 1]`) and non-spine branched commits (`[0, 1, 4, 7, 10]`)
//!   followed by plain `decode_step`s.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::metal;
use model_qwen4::{
    KvDtype, LayerType, PleMode, Qwen4Config, Qwen4LoadOpts, Qwen4Model, Qwen4TreeSpec,
    ToyPackKind, generate_toy_pack,
};

const SEED: u64 = 0x5452_4545_5041_5231;

fn toy_cfg_tree() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    cfg.text_config.indexer_budget = 8;
    cfg.text_config.indexer_compress_ratio = 4;
    cfg.text_config.max_position_embeddings = 128;
    cfg.validate().unwrap();
    cfg
}

fn toy_cfg_prod_dims() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    let tc = &mut cfg.text_config;
    tc.num_hidden_layers = 2;
    tc.full_attention_interval = 2;
    tc.layer_types = vec![LayerType::LinearAttention, LayerType::FullAttention];
    tc.ple_layer_ids = vec![1];
    tc.hidden_size = 256;
    tc.hc_lowrank = 64;
    tc.linear_num_key_heads = 2;
    tc.linear_key_head_dim = 128;
    tc.linear_num_value_heads = 4;
    tc.linear_value_head_dim = 128;
    tc.num_attention_heads = 8;
    tc.num_key_value_heads = 1;
    tc.head_dim = 256;
    tc.partial_rotary_factor = 0.25;
    tc.mrope_section = [8, 12, 12];
    tc.indexer_n_heads = 2;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 128;
    tc.indexer_budget = 132;
    tc.indexer_compress_ratio = 4;
    tc.moe_intermediate_size = 64;
    tc.shared_expert_intermediate_size = 64;
    tc.ple_embed_dim = 128;
    tc.vocab_size = 64;
    tc.max_position_embeddings = 256;
    cfg.validate().unwrap();
    cfg
}

fn assert_zero_ulp(label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            e.to_bits(),
            "{label}: 0-ULP mismatch at idx {i}: got={g} (0x{:08x}) vs expected={e} (0x{:08x})",
            g.to_bits(),
            e.to_bits()
        );
    }
}

fn path_to_node(parents: &[u32], node: usize) -> Vec<u32> {
    let mut path = Vec::new();
    let mut cur = node;
    loop {
        path.push(cur as u32);
        let p = parents[cur];
        if p == u32::MAX {
            break;
        }
        cur = p as usize;
    }
    path.reverse();
    path
}

fn run_tree_parity_suite(
    label: &str,
    model: &Qwen4Model<gpu_rt::MetalBackend>,
    max_ctx: u32,
    pos0: u32,
) {
    let bk = model.backend();
    let vocab = model.config().text_config.vocab_size;

    // 12-node multi-fork BFS-ordered tree (3 forks at 0, 1, 4; depths 0..5; single-child nodes
    // with parent != t - 1 to exercise non-fork-count-based fork_slot allocation).
    let parents: Vec<u32> = vec![u32::MAX, 0, 0, 1, 1, 2, 3, 4, 4, 6, 7, 9];
    let tree_tokens: Vec<u32> = (0..12u32).map(|i| (17 + i * 5) % vocab).collect();
    let spec = Qwen4TreeSpec::from_parents(&parents).unwrap();
    assert!(!spec.is_chain);
    assert_eq!(spec.max_depth, 5);

    let prefix: Vec<u32> = (0..pos0).map(|i| (3 + i * 7) % vocab).collect();

    let mut verify_state = model.new_state(max_ctx).unwrap();
    model.prefill(&mut verify_state, &prefix).unwrap();
    let mut snap = model.alloc_recurrent_snapshot(&verify_state).unwrap();
    let step = model
        .verify_tree_into(&mut verify_state, &mut snap, &tree_tokens, &spec, None)
        .unwrap();
    assert_eq!(verify_state.seq_len(), pos0);
    assert_eq!(verify_state.rope_pos(), pos0);
    assert_eq!(step.rows(), 12);

    for t in 0..12usize {
        let p_indices = path_to_node(&parents, t);
        let p_tokens: Vec<u32> = p_indices
            .iter()
            .map(|&idx| tree_tokens[idx as usize])
            .collect();

        let mut ref_state = model.new_state(max_ctx).unwrap();
        model.prefill(&mut ref_state, &prefix).unwrap();
        for &tok in &p_tokens {
            model.decode_step(&mut ref_state, tok).unwrap();
        }
        let ref_logits = model.logits_f32(&ref_state).unwrap();
        let got_logits = step.logits_row_f32(bk.as_ref(), t as u32).unwrap();
        assert_zero_ulp(&format!("{label} node {t}"), &got_logits, &ref_logits);
        assert_eq!(
            step.argmax(t as u32).unwrap(),
            model.argmax(&ref_state).unwrap(),
            "{label} node {t} argmax"
        );
    }

    // Verify commit_accepted_path on both a contiguous spine [0, 1] and a non-spine branch
    // [0, 1, 4, 7, 10], followed by 3 plain decode_steps!
    let follow_tokens: Vec<u32> = (0..3u32).map(|i| (29 + i * 3) % vocab).collect();
    for (path_name, path) in [
        ("spine", vec![0u32, 1]),
        ("branch", vec![0u32, 1, 4, 7, 10]),
    ] {
        let acc_tokens: Vec<u32> = path.iter().map(|&idx| tree_tokens[idx as usize]).collect();

        let mut st = model.new_state(max_ctx).unwrap();
        model.prefill(&mut st, &prefix).unwrap();
        let mut sn = model.alloc_recurrent_snapshot(&st).unwrap();
        let _ = model
            .verify_tree_into(&mut st, &mut sn, &tree_tokens, &spec, None)
            .unwrap();
        model
            .commit_accepted_path(&mut st, &sn, pos0, &path, &acc_tokens)
            .unwrap();
        assert_eq!(st.seq_len(), pos0 + path.len() as u32);
        assert_eq!(st.rope_pos(), pos0 + path.len() as u32);

        let mut ref_st = model.new_state(max_ctx).unwrap();
        model.prefill(&mut ref_st, &prefix).unwrap();
        for &tok in &acc_tokens {
            model.decode_step(&mut ref_st, tok).unwrap();
        }
        assert_zero_ulp(
            &format!("{label} commit {path_name} immediate"),
            &model.logits_f32(&st).unwrap(),
            &model.logits_f32(&ref_st).unwrap(),
        );

        for (step_i, &ftok) in follow_tokens.iter().enumerate() {
            model.decode_step(&mut st, ftok).unwrap();
            model.decode_step(&mut ref_st, ftok).unwrap();
            assert_zero_ulp(
                &format!("{label} commit {path_name} follow {step_i}"),
                &model.logits_f32(&st).unwrap(),
                &model.logits_f32(&ref_st).unwrap(),
            );
        }
    }
}

#[test]
fn tree_verify_zero_ulp_dense_and_sparse_q8_and_fp16() {
    let Ok(bk) = metal() else {
        return;
    };
    let bk = Arc::new(bk);
    let cfg = toy_cfg_tree();
    let dir = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();

    for kv_dtype in [KvDtype::Q8, KvDtype::Fp16] {
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Resident,
            kv_dtype,
            max_ctx: 64,
            max_chunk: 32,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load_arc(Arc::clone(&bk), dir.path(), &opts).unwrap();
        run_tree_parity_suite(&format!("tiny_{kv_dtype:?}_dense"), &model, 64, 5);
        run_tree_parity_suite(&format!("tiny_{kv_dtype:?}_sparse"), &model, 64, 13);
    }
}

#[test]
fn tree_verify_zero_ulp_production_dims_vec4_and_fast_qsa() {
    let Ok(bk) = metal() else {
        return;
    };
    let bk = Arc::new(bk);
    let cfg = toy_cfg_prod_dims();
    let dir = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0xBEEF).unwrap();

    for kv_dtype in [KvDtype::Q8, KvDtype::Fp16] {
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Resident,
            kv_dtype,
            max_ctx: 192,
            max_chunk: 64,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load_arc(Arc::clone(&bk), dir.path(), &opts).unwrap();
        // pos0=127 crosses SPLIT_BLK=128 in dense QSA_FAST_*_TREE;
        // pos0=134 exercises sparse VEC4 scoring across pre-existing + straddling + path-local groups.
        run_tree_parity_suite(&format!("prod_{kv_dtype:?}_dense_splitk"), &model, 192, 127);
        run_tree_parity_suite(&format!("prod_{kv_dtype:?}_sparse_vec4"), &model, 192, 134);
    }
}
