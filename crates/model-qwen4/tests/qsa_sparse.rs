//! End-to-end Metal GPU verification tests for Wave Q3a Sparse 1M QSA Compressed MQA Indexer:
//! 1. Toy pack (`indexer_budget = 8`, `compress_ratio = 4`, `max_ctx = 64`):
//!    - Sparse prefill (`L = 20 > budget = 8`) vs FP32 `TwinModel`: 100% exact `selected_groups`
//!      match across every position, compressed `k_groups` parity, logits `max_abs < 5e-3`, 100%
//!      argmax match.
//!    - Sparse incremental decode (`prefill 5 + decode 15 = 20`, crossing multiple
//!      `compress_ratio = 4` boundaries and `L > budget`): matches Metal full prefill
//!      (`max_abs < 1e-4`) AND FP32 `TwinModel` (`max_abs < 5e-3`, 100% argmax).
//! 2. Both `KvDtype::Fp16` and `KvDtype::Q8` in sparse mode (`L = 20 > budget = 8`).
//! 3. Both BF16 and MLX 4-bit/8-bit weights (with quantized `index_qk_proj`) in sparse mode.
//! 4. Snapshot/restore across `compress_ratio = 4` group boundaries in sparse mode (`pos = 10` ->
//!    advance 6 across groups 2 & 3 -> restore -> diverge -> restore -> replay: bitwise identical).
//! 5. Long-context scaling & tie-breaking: `ctx = 4096` (`budget = 2048`, top-`512` groups + tail
//!    `0..3`, real 35B-A3B `4Q/1KV × 128` indexer dims), exact deterministic tie-breaking, and
//!    `1M`-context (`262,144` groups = `64 MiB` F16) Metal top-`512` selection smoke test.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, metal};
use half::f16;
use model_qwen4::gpu::Kit;
use model_qwen4::ple_hash::SplitMix64;
use model_qwen4::qsa_indexer::score_and_select_topk_gpu;
use model_qwen4::twin::AttnBlockWeights;
use model_qwen4::twin::ops::{apply_partial_rope_inplace, rmsnorm_plus1};
use model_qwen4::{
    AdmitOpts, KvDtype, PleMode, Qwen4Config, Qwen4LoadOpts, Qwen4Model, ToyPackKind, TwinModel,
    argmax, generate_toy_pack, max_abs_diff, write_external_ple_q8,
};

const SEED: u64 = 0x0000_0000_5A3A_435B;

/// Builds a compact 4-layer config with `group_size = 32`-aligned inner dimensions (so MLX 4/8-bit
/// `ops::q_affine` runs natively on `index_qk_proj` and all projections) and `indexer_budget = 8`,
/// `compress_ratio = 4` so `L = 20` strongly exercises sparse QSA selection!
fn toy_sparse_q32_config() -> Qwen4Config {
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
    tc.indexer_n_heads = 4;
    tc.indexer_kv_heads = 1;
    tc.indexer_head_dim = 16;
    tc.indexer_compress_ratio = 4;
    tc.indexer_budget = 8;
    cfg.validate().expect("toy_sparse_q32_config valid");
    cfg
}

/// Extracts the exact per-token inputs `x_attn[0..T]` entering the QSA layer (layer 3) from
/// `TwinModel`, along with the exact `TwinModel` selected positions for every token `t = 0..T`.
fn twin_qsa_layer_inputs_and_selections(
    twin: &TwinModel,
    seq: &[u32],
    qsa_layer_idx: usize,
) -> (Vec<Vec<f32>>, Vec<Vec<u32>>) {
    let mut st = twin.new_state();
    let hc_count = twin.config.text_config.hc_count as usize;
    let mut hs: Vec<Vec<f32>> = seq
        .iter()
        .map(|&tok| {
            let emb = twin.embed_tokens.row(tok as usize);
            let mut h = Vec::with_capacity(hc_count * emb.len());
            for _ in 0..hc_count {
                h.extend_from_slice(emb);
            }
            h
        })
        .collect();

    for (i, layer) in twin.layers.iter().enumerate() {
        if let Some(ref ple_w) = layer.ple {
            let ple_st = st.ple_states[i].as_mut().expect("ple state");
            ple_w.prefill(ple_st, seq, &mut hs);
        }

        let mut x_attns = Vec::with_capacity(seq.len());
        let mut inj_attns = Vec::with_capacity(seq.len());
        for h in &hs {
            let (x_in, inj) = layer.attn_hc.pre_block(h);
            x_attns.push(x_in);
            inj_attns.push(inj);
        }

        if i == qsa_layer_idx {
            let qsa_w = match &layer.attn {
                AttnBlockWeights::Qsa(q) => q,
                AttnBlockWeights::DeltaNet(_) => panic!("layer {i} is not QSA"),
            };
            let qsa_st = st.qsa_states[i].as_mut().expect("qsa state");
            // Populate full twin QSA state by running prefill, then compute exact select_positions.
            let _ = qsa_w.prefill(qsa_st, &x_attns);

            let idx_q_len = qsa_w.idx_n_heads * qsa_w.idx_head_dim;
            let idx_k_len = qsa_w.idx_kv_heads * qsa_w.idx_head_dim;
            let idx_rdim = qsa_w.rotary_dim.min(qsa_w.idx_head_dim);
            let mut selections = Vec::with_capacity(seq.len());
            for (pos, x) in x_attns.iter().enumerate() {
                let mut iqk = vec![0.0f32; idx_q_len + idx_k_len];
                qsa_w.index_qk_proj.matvec(x, &mut iqk);
                let mut q_idx = vec![0.0f32; idx_q_len];
                for h in 0..qsa_w.idx_n_heads {
                    let src = &iqk[h * qsa_w.idx_head_dim..(h + 1) * qsa_w.idx_head_dim];
                    let dst = &mut q_idx[h * qsa_w.idx_head_dim..(h + 1) * qsa_w.idx_head_dim];
                    rmsnorm_plus1(src, &qsa_w.idx_q_layernorm, qsa_w.eps, dst);
                    apply_partial_rope_inplace(dst, idx_rdim, pos, qsa_w.rope_theta);
                }
                let sel: Vec<u32> = qsa_w
                    .select_positions(qsa_st, &q_idx, pos)
                    .into_iter()
                    .map(|p| p as u32)
                    .collect();
                selections.push(sel);
            }
            return (x_attns, selections);
        }

        let attn_outs = match &layer.attn {
            AttnBlockWeights::DeltaNet(dn) => {
                let dn_st = st.deltanet_states[i].as_mut().expect("dn state");
                dn.prefill(dn_st, &x_attns)
            }
            AttnBlockWeights::Qsa(qsa) => {
                let qsa_st = st.qsa_states[i].as_mut().expect("qsa state");
                qsa.prefill(qsa_st, &x_attns)
            }
        };
        for t in 0..seq.len() {
            layer
                .attn_hc
                .writeback(&mut hs[t], &attn_outs[t], &inj_attns[t]);
        }
        for h in &mut hs {
            let (x_mlp, inj_mlp) = layer.mlp_hc.pre_block(h);
            let mlp_out = layer.moe.forward_token(&x_mlp);
            layer.mlp_hc.writeback(h, &mlp_out, &inj_mlp);
        }
    }
    panic!("qsa_layer_idx {qsa_layer_idx} out of range");
}

/// Exact FP32 CPU reference for group scoring + top-K selection (matching `twin/qsa.rs`).
#[allow(clippy::too_many_arguments)]
fn cpu_ref_score_and_select(
    q_idx: &[f32],
    k_groups_f32: &[f32],
    rows: usize,
    pos0: usize,
    idx_n_heads: usize,
    idx_kv_heads: usize,
    idx_head_dim: usize,
    compress_ratio: usize,
    budget: usize,
) -> Vec<Vec<u32>> {
    let idx_q_len = idx_n_heads * idx_head_dim;
    let idx_k_len = idx_kv_heads * idx_head_dim;
    let gqa = idx_n_heads / idx_kv_heads;
    let inv_sqrt = 1.0f32 / (idx_head_dim as f32).sqrt();
    let group_budget = budget / compress_ratio;

    let mut out = Vec::with_capacity(rows);
    for t in 0..rows {
        let pos = pos0 + t;
        let total_len = pos + 1;
        if total_len <= budget {
            out.push((0..total_len as u32).collect());
            continue;
        }
        let num_complete = total_len / compress_ratio;
        let q_row = &q_idx[t * idx_q_len..(t + 1) * idx_q_len];
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(num_complete);
        for g in 0..num_complete {
            let kg_base = g * idx_k_len;
            let mut score = 0.0f32;
            for h in 0..idx_n_heads {
                let kh = h / gqa;
                let qv = &q_row[h * idx_head_dim..(h + 1) * idx_head_dim];
                let kv =
                    &k_groups_f32[kg_base + kh * idx_head_dim..kg_base + (kh + 1) * idx_head_dim];
                let mut dot = 0.0f32;
                for d in 0..idx_head_dim {
                    dot += qv[d] * kv[d];
                }
                if dot > 0.0 {
                    score += dot;
                }
            }
            scores.push((g, score * inv_sqrt));
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(group_budget.min(num_complete));
        scores.sort_by_key(|&(g, _)| g);

        let tail_start = num_complete * compress_ratio;
        let mut pos_list =
            Vec::with_capacity(scores.len() * compress_ratio + (total_len - tail_start));
        for &(g, _) in &scores {
            for s in 0..compress_ratio {
                pos_list.push((g * compress_ratio + s) as u32);
            }
        }
        for p in tail_start..total_len {
            pos_list.push(p as u32);
        }
        out.push(pos_list);
    }
    out
}

#[test]
fn sparse_bf16_prefill_and_incremental_decode_match_twin_and_exact_groups() {
    let cfg = Qwen4Config::tiny_toy();
    assert_eq!(cfg.text_config.indexer_budget, 8);
    assert_eq!(cfg.text_config.indexer_compress_ratio, 4);

    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen toy bf16");
    let (_rep, twin) =
        TwinModel::load_dir(pack.path(), &AdmitOpts::text_only()).expect("load twin");

    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 32, // single-batch sparse prefill over all 20 tokens!
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let model = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        pack.path(),
        &opts,
        false,
        Elem::F32,
    )
    .expect("load metal");

    // 20-token sequence (`L = 20 > budget = 8`, 5 complete groups + 0 tail; also crosses EOS = 2
    // and multiple compress_ratio = 4 boundaries).
    let seq: [u32; 20] = [
        5, 12, 2, 19, 31, 7, 44, 18, 29, 53, 11, 37, 61, 4, 23, 48, 15, 2, 39, 56,
    ];

    // 1. FP32 Twin reference over all 20 steps.
    let mut twin_st = twin.new_state();
    let twin_logits = twin.prefill(&mut twin_st, &seq).expect("twin prefill");
    let (x_l3, twin_selections) = twin_qsa_layer_inputs_and_selections(&twin, &seq, 3);

    // 2. Metal full sparse prefill (`L = 20 > budget = 8`).
    let mut st_full = model.new_state(64).expect("st_full");
    model
        .prefill(&mut st_full, &seq)
        .expect("metal full prefill");
    assert_eq!(st_full.seq_len(), 20);

    // Verify compressed k_groups cache count & numerical parity against Twin.
    let (n_groups, tail_len, gpu_kg) = model
        .qsa_indexer_k_groups_f32(&st_full, 3)
        .expect("read k_groups");
    assert_eq!(n_groups, 5, "20 / 4 = 5 complete groups");
    assert_eq!(tail_len, 0, "20 % 4 = 0 unfinished tail tokens");
    let twin_qsa_st = twin_st.qsa_states[3].as_ref().expect("twin qsa st");
    let kg_diff = max_abs_diff(&gpu_kg, &twin_qsa_st.idx_k_groups);
    assert!(
        kg_diff < 5e-3,
        "compressed k_groups Metal vs Twin max_abs={kg_diff:.3e}"
    );

    // Verify 100% exact selected_groups / selected_positions match across ALL 20 positions!
    let mut sparse_positions_checked = 0usize;
    for pos in 0..seq.len() {
        let gpu_sel = model
            .qsa_probe_selected_positions(&st_full, 3, &x_l3[pos], pos as u32)
            .expect("probe sel");
        assert_eq!(
            gpu_sel, twin_selections[pos],
            "selected positions mismatch at pos={pos}: gpu={gpu_sel:?} twin={:?}",
            twin_selections[pos]
        );
        if (pos + 1) / 4 > 2 {
            // Confirm sparse selection strictly dropped groups (< pos + 1)!
            assert!(
                gpu_sel.len() < pos + 1,
                "expected sparse pruning at pos={pos}, got len={}",
                gpu_sel.len()
            );
            sparse_positions_checked += 1;
        }
    }
    assert_eq!(
        sparse_positions_checked, 9,
        "positions 11..=19 (9 positions) must all exercise sparse group pruning"
    );

    let full_logits = model.logits_f32(&st_full).expect("full logits");
    let full_vs_twin = max_abs_diff(&full_logits, &twin_logits[19]);
    assert!(
        full_vs_twin < 5e-3,
        "BF16 sparse full prefill vs Twin max_abs={full_vs_twin:.3e} >= 5e-3"
    );
    assert_eq!(
        model.argmax(&st_full).expect("full argmax"),
        argmax(&twin_logits[19]) as u32
    );

    // 3. Sparse incremental decode: prefill 5 (dense, mid-group tail=1) + decode 15 = 20!
    let mut st_inc = model.new_state(64).expect("st_inc");
    model.prefill(&mut st_inc, &seq[..5]).expect("prefill 5");
    let (g5, t5, _) = model.qsa_indexer_k_groups_f32(&st_inc, 3).expect("kg 5");
    assert_eq!((g5, t5), (1, 1), "after 5 tokens: 1 group + 1 tail");

    let mut max_inc_vs_twin =
        max_abs_diff(&model.logits_f32(&st_inc).expect("l4"), &twin_logits[4]);
    assert_eq!(
        model.argmax(&st_inc).expect("argmax 4"),
        argmax(&twin_logits[4]) as u32
    );

    for (off, &tok) in seq[5..].iter().enumerate() {
        let pos = 5 + off;
        model.decode_step(&mut st_inc, tok).expect("decode step");
        let gl = model.logits_f32(&st_inc).expect("dec logits");
        let diff = max_abs_diff(&gl, &twin_logits[pos]);
        max_inc_vs_twin = max_inc_vs_twin.max(diff);
        assert_eq!(
            model.argmax(&st_inc).expect("dec argmax"),
            argmax(&twin_logits[pos]) as u32,
            "sparse decode argmax mismatch at pos {pos}"
        );
    }
    assert!(
        max_inc_vs_twin < 5e-3,
        "BF16 sparse prefill(5)+decode(15) vs Twin max_abs={max_inc_vs_twin:.3e} >= 5e-3"
    );

    // Incremental decode vs Metal full prefill at pos = 19 must be near-zero (< 1e-4)!
    let inc_last = model.logits_f32(&st_inc).expect("inc last");
    let inc_vs_full = max_abs_diff(&inc_last, &full_logits);
    assert!(
        inc_vs_full < 1e-4,
        "Metal sparse prefill(5)+decode(15) vs full prefill(20) max_abs={inc_vs_full:.3e} >= 1e-4"
    );

    // Also test multi-chunk prefill (`max_chunk = 7`, straddling budget=8 & compress_ratio=4).
    let opts_chunked = Qwen4LoadOpts {
        max_chunk: 7,
        ..opts
    };
    let model_chunked = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        pack.path(),
        &opts_chunked,
        false,
        Elem::F32,
    )
    .expect("chunked");
    let mut st_chunked = model_chunked.new_state(64).expect("st_chunked");
    model_chunked
        .prefill(&mut st_chunked, &seq)
        .expect("chunked sparse prefill");
    let chunked_last = model_chunked.logits_f32(&st_chunked).expect("chunked last");
    let chunked_vs_full = max_abs_diff(&chunked_last, &full_logits);
    assert!(
        chunked_vs_full < 1e-4,
        "chunked(7) sparse prefill vs full prefill max_abs={chunked_vs_full:.3e} >= 1e-4"
    );

    println!(
        "QSA_SPARSE_BF16: full_vs_twin={full_vs_twin:.3e} inc_vs_twin={max_inc_vs_twin:.3e} inc_vs_full={inc_vs_full:.3e} chunk7_vs_full={chunked_vs_full:.3e} k_groups_diff={kg_diff:.3e}"
    );
}

#[test]
fn sparse_kv_dtype_q8_and_fp16_match_twin() {
    let cfg = toy_sparse_q32_config();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen bf16");
    let (_rep, twin) =
        TwinModel::load_dir(pack.path(), &AdmitOpts::text_only()).expect("load twin");

    let seq: [u32; 20] = [
        4, 11, 22, 2, 33, 44, 55, 6, 17, 28, 39, 50, 9, 18, 27, 36, 45, 54, 12, 24,
    ];
    let mut t_st = twin.new_state();
    let t_logits = twin.prefill(&mut t_st, &seq).expect("twin prefill");

    let opts_f16 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 12,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let opts_q8 = Qwen4LoadOpts {
        kv_dtype: KvDtype::Q8,
        ..opts_f16.clone()
    };

    let m_f16 = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        pack.path(),
        &opts_f16,
        false,
        Elem::F32,
    )
    .expect("f16");
    let m_q8 = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        pack.path(),
        &opts_q8,
        false,
        Elem::F32,
    )
    .expect("q8");

    let mut st_f16 = m_f16.new_state(64).expect("st_f16");
    let mut st_q8 = m_q8.new_state(64).expect("st_q8");

    // Prefill 13 tokens (already sparse: 3 complete groups + 1 tail), then decode 7 more!
    m_f16.prefill(&mut st_f16, &seq[..13]).expect("prefill f16");
    m_q8.prefill(&mut st_q8, &seq[..13]).expect("prefill q8");

    let mut max_q8_vs_f16 = max_abs_diff(
        &m_f16.logits_f32(&st_f16).unwrap(),
        &m_q8.logits_f32(&st_q8).unwrap(),
    );
    let mut max_q8_vs_twin = max_abs_diff(&m_q8.logits_f32(&st_q8).unwrap(), &t_logits[12]);
    assert_eq!(m_q8.argmax(&st_q8).unwrap(), argmax(&t_logits[12]) as u32);
    assert_eq!(m_f16.argmax(&st_f16).unwrap(), argmax(&t_logits[12]) as u32);

    for (off, &tok) in seq[13..].iter().enumerate() {
        let pos = 13 + off;
        m_f16.decode_step(&mut st_f16, tok).expect("dec f16");
        m_q8.decode_step(&mut st_q8, tok).expect("dec q8");
        let lf = m_f16.logits_f32(&st_f16).unwrap();
        let lq = m_q8.logits_f32(&st_q8).unwrap();
        max_q8_vs_f16 = max_q8_vs_f16.max(max_abs_diff(&lf, &lq));
        max_q8_vs_twin = max_q8_vs_twin.max(max_abs_diff(&lq, &t_logits[pos]));
        assert_eq!(
            m_f16.argmax(&st_f16).unwrap(),
            argmax(&t_logits[pos]) as u32,
            "sparse FP16 KV argmax mismatch at pos {pos}"
        );
        assert_eq!(
            m_q8.argmax(&st_q8).unwrap(),
            argmax(&t_logits[pos]) as u32,
            "sparse Q8 KV argmax mismatch at pos {pos}"
        );
    }

    assert!(
        max_q8_vs_f16 < 2e-2,
        "sparse Q8 vs FP16 KV max_abs={max_q8_vs_f16:.3e} >= 2e-2"
    );
    assert!(
        max_q8_vs_twin < 2e-2,
        "sparse Q8 vs Twin max_abs={max_q8_vs_twin:.3e} >= 2e-2"
    );
    println!("QSA_SPARSE_KV_Q8: q8_vs_f16={max_q8_vs_f16:.3e} q8_vs_twin={max_q8_vs_twin:.3e}");
}

#[test]
fn sparse_mlx_4bit_and_8bit_weights_match_twin() {
    let cfg = toy_sparse_q32_config();
    let seq: [u32; 20] = [
        7, 13, 21, 2, 34, 42, 55, 8, 16, 24, 32, 40, 48, 56, 5, 19, 27, 35, 43, 51,
    ];

    // --- Case A: MLX 8-bit (`mlx-lm`, group_size=32) including quantized `index_qk_proj` ---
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
    let (x8_l3, sel8_twin) = twin_qsa_layer_inputs_and_selections(&twin8, &seq, 3);

    let opts8 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 16,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let m8 = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        mlx8_pack.path(),
        &opts8,
        false,
        Elem::F32,
    )
    .expect("load m8");
    let mut st8 = m8.new_state(64).expect("st8");
    m8.prefill(&mut st8, &seq[..5]).expect("m8 prefill 5");
    let mut max_err_8 = 0.0f32;
    for (off, &tok) in seq[5..].iter().enumerate() {
        let pos = 5 + off;
        m8.decode_step(&mut st8, tok).expect("m8 dec");
        let gl = m8.logits_f32(&st8).unwrap();
        max_err_8 = max_err_8.max(max_abs_diff(&gl, &t8_logits[pos]));
        assert_eq!(
            m8.argmax(&st8).unwrap(),
            argmax(&t8_logits[pos]) as u32,
            "sparse MLX 8-bit argmax mismatch at pos {pos}"
        );
    }
    assert!(max_err_8 < 1e-2, "sparse MLX 8-bit max_abs={max_err_8:.3e}");
    for pos in 11..seq.len() {
        let gpu_sel = m8
            .qsa_probe_selected_positions(&st8, 3, &x8_l3[pos], pos as u32)
            .expect("probe m8");
        assert_eq!(
            gpu_sel, sel8_twin[pos],
            "MLX 8-bit selection mismatch at pos {pos}"
        );
    }

    // --- Case B: MLX 4-bit mixed (`mlx-vlm`, group_size=32) + external lossless Q8 PLE ---
    let mlx4_pack = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxVlmMixed {
            default_bits: 4,
            group_size: 32,
            ple_bits: 4,
        },
        SEED,
    )
    .expect("gen mlx4");
    let ext_dir = tempfile::TempDir::new().expect("ext dir");
    let ext_q8 = ext_dir.path().join("ple_ngram_q8.safetensors");
    write_external_ple_q8(&ext_q8, &cfg, SEED).expect("write ext q8");

    let mut t4_opts = AdmitOpts::text_only();
    t4_opts.ple_path = Some(ext_q8.clone());
    let (_rep4, twin4) = TwinModel::load_dir(mlx4_pack.path(), &t4_opts).expect("twin4");
    let mut t4_st = twin4.new_state();
    let t4_logits = twin4.prefill(&mut t4_st, &seq).expect("twin4 prefill");
    let (x4_l3, sel4_twin) = twin_qsa_layer_inputs_and_selections(&twin4, &seq, 3);

    let opts4 = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: Some(ext_q8),
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Q8,
        max_ctx: 64,
        max_chunk: 11,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let m4 = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        mlx4_pack.path(),
        &opts4,
        false,
        Elem::F32,
    )
    .expect("load m4");
    let mut st4 = m4.new_state(64).expect("st4");
    m4.prefill(&mut st4, &seq[..5]).expect("m4 prefill 5");
    let mut max_err_4 = 0.0f32;
    for (off, &tok) in seq[5..].iter().enumerate() {
        let pos = 5 + off;
        m4.decode_step(&mut st4, tok).expect("m4 dec");
        let gl = m4.logits_f32(&st4).unwrap();
        max_err_4 = max_err_4.max(max_abs_diff(&gl, &t4_logits[pos]));
        assert_eq!(
            m4.argmax(&st4).unwrap(),
            argmax(&t4_logits[pos]) as u32,
            "sparse MLX 4-bit + Q8 KV argmax mismatch at pos {pos}"
        );
    }
    assert!(
        max_err_4 < 2e-2,
        "sparse MLX 4-bit + Q8 KV max_abs={max_err_4:.3e}"
    );
    for pos in 11..seq.len() {
        let gpu_sel = m4
            .qsa_probe_selected_positions(&st4, 3, &x4_l3[pos], pos as u32)
            .expect("probe m4");
        assert_eq!(
            gpu_sel, sel4_twin[pos],
            "MLX 4-bit selection mismatch at pos {pos}"
        );
    }

    println!("QSA_SPARSE_MLX: mlx8_max_abs={max_err_8:.3e} mlx4_q8kv_max_abs={max_err_4:.3e}");
}

#[test]
fn sparse_snapshot_restore_across_group_boundaries_is_bitwise_identical() {
    let cfg = Qwen4Config::tiny_toy();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen toy");

    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: None,
        allow_lossy_ple: false,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 16,
        exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
    };
    let model = Qwen4Model::load(metal().expect("metal"), pack.path(), &opts).expect("load");

    // Prefix of 10 tokens (> budget = 8, mid-group: 2 complete groups [0..8] + 2 tail [8, 9]).
    let prefix: [u32; 10] = [3, 8, 15, 22, 29, 41, 52, 7, 19, 34];
    // Branch A & B each advance 6 tokens (pos 10..16), completing groups 2 & 3 and overwriting k_raw_tail!
    let tail_a: [u32; 6] = [36, 43, 50, 57, 14, 27];
    let tail_b: [u32; 6] = [11, 18, 25, 32, 47, 59];

    let mut st = model.new_state(64).expect("state");
    model.prefill(&mut st, &prefix).expect("prefill 10");
    assert_eq!(st.seq_len(), 10);
    let (g10, t10, _) = model.qsa_indexer_k_groups_f32(&st, 3).expect("kg 10");
    assert_eq!((g10, t10), (2, 2), "pos 10 => 2 complete groups + 2 tail");

    let snap = model.snapshot_recurrent(&st).expect("snapshot at pos 10");

    // Run 1: advance 6 tokens along branch A (crossing group boundaries at 12 and 16, sparse mode).
    let mut run1 = Vec::with_capacity(tail_a.len());
    for &tok in &tail_a {
        model.decode_step(&mut st, tok).expect("decode a");
        run1.push(model.logits_f32(&st).expect("logits a"));
    }
    assert_eq!(st.seq_len(), 16);
    let (g16, t16, _) = model.qsa_indexer_k_groups_f32(&st, 3).expect("kg 16");
    assert_eq!((g16, t16), (4, 0));

    // Restore to pos = 10, run divergent branch B (overwriting groups 2, 3 and k_raw_tail!), restore again.
    model
        .restore_recurrent(&mut st, &snap, 10)
        .expect("restore before b");
    let (gr1, tr1, _) = model.qsa_indexer_k_groups_f32(&st, 3).expect("kg restored");
    assert_eq!((gr1, tr1), (2, 2));
    for &tok in &tail_b {
        model.decode_step(&mut st, tok).expect("decode b");
    }

    model
        .restore_recurrent(&mut st, &snap, 10)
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
            a_bits,
            b_bits,
            "sparse QSA rollback replay step {i} (pos {}) must be bitwise identical",
            10 + i
        );
    }

    // Also verify reset_state after sparse execution matches a brand-new state bitwise.
    model.reset_state(&mut st).expect("reset_state");
    let (g0, t0, _) = model.qsa_indexer_k_groups_f32(&st, 3).expect("kg 0");
    assert_eq!((g0, t0), (0, 0));
    let full_seq: Vec<u32> = prefix.iter().chain(&tail_a).copied().collect();
    model.prefill(&mut st, &full_seq).expect("re-prefill");
    let after_reset = model.logits_f32(&st).expect("after reset");

    let mut fresh = model.new_state(64).expect("fresh");
    model.prefill(&mut fresh, &full_seq).expect("fresh prefill");
    let from_fresh = model.logits_f32(&fresh).expect("from fresh");
    assert_eq!(
        after_reset.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        from_fresh.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "reset_state after sparse run must match fresh state bitwise"
    );
}

#[test]
fn long_context_4096_and_tie_breaking_and_1m_memory_smoke() {
    let backend = Arc::new(metal().expect("metal"));
    let kit = Kit::new(backend).expect("kit");

    // Real Qwen4-35B-A3B indexer geometry: 4 Q heads, 1 KV head, head_dim = 128,
    // compress_ratio = 4, budget = 2048 -> top-512 complete groups + 0..3 tail tokens.
    let idx_n_heads = 4u32;
    let idx_kv_heads = 1u32;
    let idx_head_dim = 128u32;
    let compress_ratio = 4u32;
    let budget = 2048u32;

    // --- Part A: ctx = 4096 (1024 complete groups, 4 query rows testing tail lengths 1, 2, 3, 0) ---
    let ctx_4k = 4096usize;
    let groups_4k = ctx_4k / compress_ratio as usize; // 1024
    let mut rng = SplitMix64::new(SEED ^ 0x4096_2048);

    // Generate F16 k_groups so GPU and CPU reference see identical F16 values.
    let mut kg_f16_vals = Vec::with_capacity(groups_4k * idx_head_dim as usize);
    let mut kg_bytes = Vec::with_capacity(groups_4k * idx_head_dim as usize * 2);
    for _ in 0..(groups_4k * idx_head_dim as usize) {
        let u = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        let h = f16::from_f32((u * 2.0 - 1.0) * 1.5);
        kg_f16_vals.push(h.to_f32());
        kg_bytes.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    let k_groups_4k = kit
        .upload_weights(Elem::F16, kg_f16_vals.len() as u64, &kg_bytes)
        .expect("upload 4k k_groups");

    let rows = 4u32;
    let pos0 = 4092u32; // queries at pos = 4092 (tail=1), 4093 (tail=2), 4094 (tail=3), 4095 (tail=0)
    let mut q_vals = Vec::with_capacity((rows * idx_n_heads * idx_head_dim) as usize);
    for _ in 0..(rows * idx_n_heads * idx_head_dim) {
        let u = (rng.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        q_vals.push((u * 2.0 - 1.0) * 1.5);
    }
    let q_view = kit.upload_weights_f32(&q_vals).expect("upload q_idx");

    let gpu_4k = score_and_select_topk_gpu(
        &kit,
        &q_view,
        &k_groups_4k,
        rows,
        pos0,
        idx_n_heads,
        idx_kv_heads,
        idx_head_dim,
        compress_ratio,
        budget,
    )
    .expect("gpu 4k top-512");

    let cpu_4k = cpu_ref_score_and_select(
        &q_vals,
        &kg_f16_vals,
        rows as usize,
        pos0 as usize,
        idx_n_heads as usize,
        idx_kv_heads as usize,
        idx_head_dim as usize,
        compress_ratio as usize,
        budget as usize,
    );

    let expected_lens = [2049usize, 2050, 2051, 2048];
    for t in 0..rows as usize {
        assert_eq!(
            gpu_4k[t].len(),
            expected_lens[t],
            "4K row {t} (pos {}) selected len mismatch",
            pos0 as usize + t
        );
        assert_eq!(
            gpu_4k[t],
            cpu_4k[t],
            "4K row {t} (pos {}) top-512 positions mismatch between Metal and CPU",
            pos0 as usize + t
        );
        // Verify strictly ascending order.
        assert!(gpu_4k[t].windows(2).all(|w| w[0] < w[1]));
    }

    // --- Part B: Exact deterministic tie-breaking (identical & all-zero scores -> lowest group idx wins) ---
    let mut tied_kg_f32 = vec![0.0f32; groups_4k * idx_head_dim as usize];
    let mut tied_kg_bytes = Vec::with_capacity(tied_kg_f32.len() * 2);
    for g in 0..groups_4k {
        // Three score tiers: groups divisible by 7 have highest score (+1), even groups tied at mid (+0.5),
        // others at 0.0 -> forces exact boundary ties at rank 512!
        let val = if g % 7 == 0 {
            1.0f32
        } else if g % 2 == 0 {
            0.5f32
        } else {
            0.0f32
        };
        let h = f16::from_f32(val);
        for d in 0..idx_head_dim as usize {
            tied_kg_f32[g * idx_head_dim as usize + d] = h.to_f32();
            tied_kg_bytes.extend_from_slice(&h.to_bits().to_le_bytes());
        }
    }
    let tied_kg_view = kit
        .upload_weights(Elem::F16, tied_kg_f32.len() as u64, &tied_kg_bytes)
        .expect("upload tied kg");
    let q_ones = vec![1.0f32; (idx_n_heads * idx_head_dim) as usize];
    let q_ones_view = kit.upload_weights_f32(&q_ones).expect("upload q_ones");

    let gpu_tied = score_and_select_topk_gpu(
        &kit,
        &q_ones_view,
        &tied_kg_view,
        1,
        4095,
        idx_n_heads,
        idx_kv_heads,
        idx_head_dim,
        compress_ratio,
        budget,
    )
    .expect("gpu tied top-512");
    let cpu_tied = cpu_ref_score_and_select(
        &q_ones,
        &tied_kg_f32,
        1,
        4095,
        idx_n_heads as usize,
        idx_kv_heads as usize,
        idx_head_dim as usize,
        compress_ratio as usize,
        budget as usize,
    );
    assert_eq!(
        gpu_tied[0], cpu_tied[0],
        "deterministic tie-breaking (lower group index wins) must match CPU 100%"
    );

    // --- Part C: Full 1M-context indexer buffer (`262,144` groups = `64 MiB` F16) smoke test ---
    let groups_1m = 1_048_576u32 / compress_ratio; // 262,144
    let elems_1m = u64::from(groups_1m) * u64::from(idx_kv_heads) * u64::from(idx_head_dim);
    assert_eq!(
        elems_1m * 2,
        64 * 1024 * 1024,
        "exact 64 MiB/layer at 1M ctx"
    );
    let k_groups_1m = kit
        .alloc_state(Elem::F16, elems_1m)
        .expect("alloc 64 MiB 1M k_groups");
    // Zero the 64 MiB buffer on GPU, then plant 512 distinct high-scoring groups spread across [0, 262_144).
    let mut batch = kit.backend().begin();
    kit.zero_view(&mut batch, &k_groups_1m).expect("zero 1m");
    let ticket = kit.backend().commit(batch);
    kit.backend().wait(ticket).expect("wait zero 1m");

    let mut planted_groups: Vec<u32> = (0..512u32).map(|i| i * 511 + 17).collect();
    let one_row_bytes = host::encode_f32(Elem::F16, &vec![1.0f32; idx_head_dim as usize]);
    for &g in &planted_groups {
        let byte_off = u64::from(g) * u64::from(idx_head_dim) * 2;
        kit.backend()
            .write(&k_groups_1m.buf, byte_off, &one_row_bytes)
            .expect("write planted group");
    }

    let gpu_1m = score_and_select_topk_gpu(
        &kit,
        &q_ones_view,
        &k_groups_1m,
        1,
        1_048_575, // pos = 1M - 1 -> 262,144 complete groups, 0 tail
        idx_n_heads,
        idx_kv_heads,
        idx_head_dim,
        compress_ratio,
        budget,
    )
    .expect("gpu 1M top-512");

    planted_groups.sort_unstable();
    let mut expected_1m = Vec::with_capacity(2048);
    for g in planted_groups {
        for s in 0..compress_ratio {
            expected_1m.push(g * compress_ratio + s);
        }
    }
    assert_eq!(
        gpu_1m[0], expected_1m,
        "1M context (262,144 groups) top-512 selection must recover all 512 planted groups exactly"
    );

    println!(
        "QSA_SPARSE_SCALING: ctx_4096_top512=EXACT tie_break=EXACT ctx_1M_262144_groups_64MiB=EXACT"
    );
}
