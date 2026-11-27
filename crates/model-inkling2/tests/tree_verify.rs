//! Bit-exact (0 ULP) verification of 16-row tree verify and path commit.
//!
//! Tests a 16-row branching tree (6 leaves, depths 0..6) at real Inkling widths (D=2304, 24Q/8KV×128, mixed T4/T8
//! HR-NAX experts, looped layers with message gates, static + dynamic convs) across:
//! - 32-key tile boundary (`pos0 = 29`),
//! - sliding chunk boundary (`pos0 = 125`, CHUNK=128),
//! - full chunk boundary (`pos0 = 253`, CHUNK=256),
//! - both BF16 (`kv=16`) and Q8 (`kv=8`) stores.
//!
//! Asserts every single one of the 16 tree rows produces byte-identical FP32 logits to running its exact root-to-node
//! path 1 token at a time, and that `commit_path` on a non-contiguous side branch leaves every store buffer and
//! subsequent decoded token byte-identical to 1-at-a-time decode.

#![cfg(target_os = "macos")]

mod modelkit;

use std::sync::OnceLock;

use gpu_rt::{Backend, Elem};
use hrnax_format::Tier;
use model_common::source::PlainTensor;
use model_inkling2::taps::{TapBufs, pack_taps, pack_taps_path};
use model_inkling2::{Input, Model, ModelOpts, Taps, TextConfig, VerifyTree};
use modelkit::*;
use safetensors_mmap::Dtype;

const D: usize = 2304;
const VOCAB: usize = 1024;
const EXPERTS: usize = 12;

fn cfg() -> TextConfig {
    let mut tc = meta()["config"]["text_config"].clone();
    for (k, v) in [
        ("hidden_size", 2304),
        ("vocab_size", VOCAB as i64),
        ("unpadded_vocab_size", 1000),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 8),
        ("head_dim", 128),
        ("swa_num_attention_heads", 24),
        ("swa_num_key_value_heads", 8),
        ("swa_head_dim", 128),
        ("sliding_window_size", 1024),
        ("d_rel", 16),
        ("rel_extent", 1024),
        ("n_routed_experts", EXPERTS as i64),
        ("num_experts_per_tok", 8),
        ("intermediate_size", 1152),
        ("log_scaling_n_floor", 8192),
    ] {
        tc[k] = serde_json::json!(v);
    }
    for (k, v) in [
        ("qk_l2_clip_threshold", 22.627),
        ("rel_l2_clip_threshold", 8.0),
        ("mlp_gate_softcap", 4.0),
        ("mlp_up_softcap", 25.0),
        ("route_scale", 8.0),
        ("final_logit_softcapping", 30.0),
    ] {
        tc[k] = serde_json::json!(v);
    }
    tc["loop_config"]["gate_rank"] = serde_json::json!(64);
    TextConfig::from_json(&tc).unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vals(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n).map(|_| offset + scale * self.next()).collect()
    }
}

fn put(src: &mut MapSource, name: &str, dtype: Dtype, shape: &[usize], vals: Vec<f32>) {
    let shape: Vec<u64> = shape.iter().map(|&s| s as u64).collect();
    src.plains
        .insert(name.into(), PlainTensor::from_f32(dtype, &shape, &vals));
}

fn source(c: &TextConfig) -> &'static MapSource {
    static S: OnceLock<MapSource> = OnceLock::new();
    S.get_or_init(|| {
        let mut s = MapSource::default();
        let mut r = Rng(0x7331_2026_beef_cafe);
        let inv = |n: usize| 1.0 / (n as f32).sqrt();
        let bf = Dtype::BF16;
        let f32t = Dtype::F32;
        put(
            &mut s,
            "model.llm.embed.weight",
            bf,
            &[VOCAB, D],
            r.vals(VOCAB * D, 1.0, 0.0),
        );
        put(
            &mut s,
            "model.llm.embed_norm.weight",
            bf,
            &[D],
            r.vals(D, 0.2, 1.0),
        );
        put(
            &mut s,
            "model.llm.norm.weight",
            bf,
            &[D],
            r.vals(D, 0.2, 1.0),
        );
        put(
            &mut s,
            "model.llm.attn_res.output_query",
            f32t,
            &[D],
            r.vals(D, inv(D), 0.0),
        );
        s.hrnax_linears.insert(
            "model.llm.unembed".into(),
            hrnax_lin(999, D as u32, VOCAB as u32, Tier::T8),
        );
        let bank_t4 = hrnax_bank(5001, EXPERTS as u32, D as u32, c.inter as u32, Tier::T4);
        let bank_t8 = hrnax_bank(5002, EXPERTS as u32, D as u32, c.inter as u32, Tier::T8);
        let ncore = c.core_end - c.core_start;
        put(
            &mut s,
            "model.llm.middle_cycle_cross_pass_queries",
            f32t,
            &[2 * ncore, D],
            r.vals(2 * ncore * D, inv(D), 0.0),
        );
        put(
            &mut s,
            "model.llm.middle_cycle_cross_pass_kv_queries",
            f32t,
            &[2 * ncore, D],
            r.vals(2 * ncore * D, inv(D), 0.0),
        );
        for l in 0..c.layers {
            let p = format!("model.llm.layers.{l}.");
            let sliding = c.sliding(l);
            let (hq, hkv, hd) = c.attn_geometry(l);
            let kvw = hkv * hd;
            let dr = c.d_rel;
            let rl = c.rel_len(l);
            let kk = c.conv_k;
            let hl = |s: &mut MapSource, name: &str, i: usize, o: usize, seed: u64| {
                s.hrnax_linears.insert(
                    format!("{p}{name}"),
                    hrnax_lin(seed, i as u32, o as u32, Tier::T8),
                );
            };
            hl(&mut s, "attn.wq_du", D, hq * hd, 100 + l as u64);
            hl(&mut s, "attn.wk_dv", D, kvw, 200 + l as u64);
            hl(&mut s, "attn.wv_dv", D, kvw, 300 + l as u64);
            hl(&mut s, "attn.wr_du", D, hq * dr, 400 + l as u64);
            hl(&mut s, "attn.wo_ud", hq * hd, D, 500 + l as u64);
            hl(&mut s, "attn.gate_attn", D, hq * hd, 600 + l as u64);
            put(
                &mut s,
                &format!("{p}attn.attn_sink_proj.weight"),
                bf,
                &[hq, D],
                r.vals(hq * D, inv(D), 0.0),
            );
            put(
                &mut s,
                &format!("{p}attn.q_l2_clip.scale"),
                f32t,
                &[hq, hd],
                r.vals(hq * hd, 0.2, 1.0),
            );
            put(
                &mut s,
                &format!("{p}attn.rel_l2_clip.scale"),
                f32t,
                &[hq, dr],
                r.vals(hq * dr, 0.2, 1.0),
            );
            put(
                &mut s,
                &format!("{p}attn.rel_logits_proj.proj"),
                bf,
                &[dr, rl],
                r.vals(dr * rl, inv(dr), 0.0),
            );
            if sliding {
                put(
                    &mut s,
                    &format!("{p}attn.k_sconv.weight"),
                    f32t,
                    &[kvw, 1, kk],
                    r.vals(kvw * kk, 0.3, 0.0),
                );
                put(
                    &mut s,
                    &format!("{p}attn.v_sconv.weight"),
                    f32t,
                    &[kvw, 1, kk],
                    r.vals(kvw * kk, 0.3, 0.0),
                );
                put(
                    &mut s,
                    &format!("{p}attn_norm.weight"),
                    f32t,
                    &[D],
                    r.vals(D, 0.2, 1.0),
                );
            } else {
                for ch in ["k", "v"] {
                    put(
                        &mut s,
                        &format!("{p}attn.{ch}_sconv.static_w"),
                        f32t,
                        &[kk, kvw],
                        r.vals(kk * kvw, 0.3, 0.0),
                    );
                    put(
                        &mut s,
                        &format!("{p}attn.{ch}_sconv.weight_proj"),
                        bf,
                        &[hkv * kk, D],
                        r.vals(hkv * kk * D, inv(D), 0.0),
                    );
                }
                for ch in ["q", "k", "v"] {
                    put(
                        &mut s,
                        &format!("{p}{ch}_input_norm.weight"),
                        f32t,
                        &[D],
                        r.vals(D, 0.2, 1.0),
                    );
                }
            }
            put(
                &mut s,
                &format!("{p}attn_sconv.weight"),
                f32t,
                &[D, 1, kk],
                r.vals(D * kk, 0.3, 0.0),
            );
            put(
                &mut s,
                &format!("{p}mlp_sconv.weight"),
                f32t,
                &[D, 1, kk],
                r.vals(D * kk, 0.3, 0.0),
            );
            put(
                &mut s,
                &format!("{p}mlp_norm.weight"),
                bf,
                &[D],
                r.vals(D, 0.2, 1.0),
            );
            if l > 0 {
                let name = format!("model.llm.attn_res.attn_queries.{}", l - 1);
                if sliding {
                    put(&mut s, &name, f32t, &[D], r.vals(D, inv(D), 0.0));
                } else {
                    put(&mut s, &name, f32t, &[3, D], r.vals(3 * D, inv(D), 0.0));
                }
            }
            put(
                &mut s,
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                f32t,
                &[D],
                r.vals(D, inv(D), 0.0),
            );
            if c.in_core(l) {
                for ctl in ["attn", "k", "v", "mlp"] {
                    let g = format!("{p}controllers.{ctl}.");
                    put(
                        &mut s,
                        &format!("{g}down_weight"),
                        bf,
                        &[c.gate_rank, 2 * D],
                        r.vals(c.gate_rank * 2 * D, inv(2 * D), 0.0),
                    );
                    put(
                        &mut s,
                        &format!("{g}forget_weight"),
                        bf,
                        &[D, c.gate_rank],
                        r.vals(D * c.gate_rank, inv(c.gate_rank), 0.0),
                    );
                    put(
                        &mut s,
                        &format!("{g}gain_weight"),
                        bf,
                        &[D, c.gate_rank],
                        r.vals(D * c.gate_rank, inv(c.gate_rank), 0.0),
                    );
                }
            }
            put(
                &mut s,
                &format!("{p}mlp.gate.weight"),
                f32t,
                &[EXPERTS, D],
                r.vals(EXPERTS * D, inv(D), 0.0),
            );
            put(
                &mut s,
                &format!("{p}mlp.gate.bias"),
                f32t,
                &[EXPERTS],
                r.vals(EXPERTS, 0.1, 0.0),
            );
            s.hrnax_banks.insert(
                format!("{p}mlp.experts"),
                if l % 4 == 3 {
                    bank_t8.clone()
                } else {
                    bank_t4.clone()
                },
            );
        }
        s
    })
}

/// A rich 16-row branching tree (6 leaves, depths 0..6):
/// ```text
/// 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6   (primary branch, depth 6)
/// |    |    \-> 10 -> 11       (branch off row 3, depth 5)
/// |    \-> 8 -> 9              (branch off row 2, depth 4)
/// \-> 7                        (branch off row 1, depth 2)
/// 0 -> 12 -> 13 -> 14               (second child of root, depth 3)
/// \-> 15                       (branch off row 12, depth 2)
/// ```
const TREE_PARENTS: [u32; 16] = [
    u32::MAX, // 0 (root, d=0)
    0,        // 1 (d=1)
    1,        // 2 (d=2)
    2,        // 3 (d=3)
    3,        // 4 (d=4)
    4,        // 5 (d=5)
    5,        // 6 (d=6)
    1,        // 7 (d=2)
    2,        // 8 (d=3)
    8,        // 9 (d=4)
    3,        // 10 (d=4)
    10,       // 11 (d=5)
    0,        // 12 (d=1)
    12,       // 13 (d=2)
    13,       // 14 (d=3)
    12,       // 15 (d=2)
];

fn path_to(node: usize) -> Vec<usize> {
    let mut p = Vec::new();
    let mut cur = node;
    loop {
        p.push(cur);
        if TREE_PARENTS[cur] == u32::MAX {
            break;
        }
        cur = TREE_PARENTS[cur] as usize;
    }
    p.reverse();
    p
}

#[test]
fn tree_16_rows_and_path_commit_are_bit_exact_across_boundaries() {
    let c = cfg();
    let src = source(&c);
    let tree = VerifyTree::from_parents(&TREE_PARENTS).unwrap();
    assert_eq!(tree.rows, 16);
    assert_eq!(tree.max_depth, 6);
    assert_eq!(tree.n_paths, 6);
    assert!(!tree.is_chain());

    let tree_ids: Vec<u32> = (0..16).map(|i| 100 + i * 17).collect();
    let follow_ids: Vec<u32> = vec![501, 502, 503];

    for kv in [Elem::BF16, Elem::U8] {
        let m = Model::load(
            c.clone(),
            src,
            cx(),
            ModelOpts {
                kv,
                ..ModelOpts::default()
            },
        )
        .unwrap();
        let b = m.cx.backend().clone();

        // Test across 32-key tile boundary (29), sliding chunk boundary (125), and full chunk boundary (253).
        for pos0 in [29usize, 125, 253] {
            let prompt = ids(77 + pos0 as u64, pos0, m.cfg.unpadded_vocab);

            // 1. Run all 16 tree rows in ONE forward pass with taps.
            let mut s_tree = m.new_slot(512).unwrap();
            prefill_rows(&m, &mut s_tree, &prompt, pos0);
            let tap_ids = [1u32, 5, 11, 16];
            let tap_bufs = TapBufs::alloc(b.as_ref(), tap_ids.len() as u32, D as u32).unwrap();
            let taps_raw = tap_bufs.raw_for(16);
            let taps = Taps::new(&tap_ids, &taps_raw);
            let (logits_v, argmaxes) = m
                .step_tree_with_argmax(
                    &mut s_tree,
                    &Input::text(&tree_ids),
                    Some(&tree),
                    Some(&taps),
                )
                .unwrap();
            let mut raw_logits = vec![0u8; logits_v.bytes() as usize];
            b.read(&logits_v.buf, logits_v.offset, &mut raw_logits)
                .unwrap();
            let row_bytes = m.cfg.unpadded_vocab * 4;

            // 2. Verify EVERY SINGLE ONE of the 16 rows matches 1-token-at-a-time decode BIT-FOR-BIT!
            for node in 0..16 {
                let p = path_to(node);
                let mut s_ref = m.new_slot(512).unwrap();
                prefill_rows(&m, &mut s_ref, &prompt, pos0);
                let path_toks: Vec<u32> = p.iter().map(|&r| tree_ids[r]).collect();
                let ref_rows = decode_rows(&m, &mut s_ref, &path_toks, 1);
                let got_row = &raw_logits[node * row_bytes..(node + 1) * row_bytes];
                assert!(
                    got_row == ref_rows.last().unwrap().as_slice(),
                    "kv={kv:?} pos0={pos0} node={node} path={p:?}: tree row logits differ from 1-at-a-time!"
                );
                // Also verify precomputed GPU argmax matches!
                let f = gpu_rt::elem::host::decode_f32(Elem::F32, got_row);
                let want_am = ops::cpu::argmax(&f, 1, f.len())[0];
                assert_eq!(argmaxes[node], want_am, "argmax mismatch at node {node}");
            }

            // 3. Commit a NON-CONTIGUOUS side branch (`0 -> 1 -> 2 -> 3 -> 10 -> 11`, length 6)
            // and verify state, subsequent decoded tokens, AND packed BF16 taps are 100% BIT-EXACT!
            let side_path: [u32; 6] = [0, 1, 2, 3, 10, 11];
            let packed_tree = tap_bufs.packed_for(side_path.len() as u32);
            let ticket = m
                .commit_path_with_async(&mut s_tree, &side_path, |batch, path_view| {
                    pack_taps_path(
                        &m.kit,
                        batch,
                        &taps_raw,
                        path_view,
                        tap_ids.len() as u32,
                        16,
                        side_path.len() as u32,
                        D as u32,
                        &packed_tree,
                    )?;
                    Ok(())
                })
                .unwrap();
            b.wait(ticket).unwrap();

            // Reference: run side_path tokens 1-at-a-time (capturing taps) + follow-up tokens.
            let mut s_ref = m.new_slot(512).unwrap();
            prefill_rows(&m, &mut s_ref, &prompt, pos0);
            let side_toks: Vec<u32> = side_path.iter().map(|&r| tree_ids[r as usize]).collect();
            let ref_tap_bufs = TapBufs::alloc(b.as_ref(), tap_ids.len() as u32, D as u32).unwrap();
            let ref_taps_raw = ref_tap_bufs.raw_for(side_toks.len() as u32);
            let ref_taps = Taps::new(&tap_ids, &ref_taps_raw);
            let _ = m
                .step(&mut s_ref, &Input::text(&side_toks), Some(&ref_taps))
                .unwrap();
            let packed_ref = ref_tap_bufs.packed_for(side_toks.len() as u32);
            m.commit_with(&mut s_ref, side_toks.len() as u32, |batch| {
                pack_taps(
                    &m.kit,
                    batch,
                    &ref_taps_raw,
                    tap_ids.len() as u32,
                    side_toks.len() as u32,
                    0,
                    side_toks.len() as u32,
                    D as u32,
                    &packed_ref,
                )?;
                Ok(())
            })
            .unwrap();

            // Check packed taps byte-exact!
            let mut tb_got = vec![0u8; packed_tree.bytes() as usize];
            let mut tb_ref = vec![0u8; packed_ref.bytes() as usize];
            b.read(&packed_tree.buf, packed_tree.offset, &mut tb_got)
                .unwrap();
            b.read(&packed_ref.buf, packed_ref.offset, &mut tb_ref)
                .unwrap();
            assert!(
                tb_got == tb_ref,
                "kv={kv:?} pos0={pos0}: packed taps differ on side branch!"
            );

            // Check follow-up decode tokens byte-exact!
            let got_follow = decode_rows(&m, &mut s_tree, &follow_ids, 1);
            let ref_follow = decode_rows(&m, &mut s_ref, &follow_ids, 1);
            assert!(
                got_follow == ref_follow,
                "kv={kv:?} pos0={pos0}: follow-up logits after side-branch commit differ!"
            );
            assert_eq!(
                first_diff(&snapshot(&s_tree), &snapshot(&s_ref)),
                None,
                "kv={kv:?} pos0={pos0}: store state differs after side-branch commit!"
            );
        }
    }
}
