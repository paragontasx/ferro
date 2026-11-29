//! Milestone H4 GPU verification for `hrnax-v1` Inkling 2 packs (`PLAN-hrnax-H4.md` §4):
//! - Pinned `Config::from_json_hrnax` for real Inkling 2 Mini Cand A and Cand B configs;
//! - Exact memory bill parity (`weights.text` and `weights.vision`, bytes AND buffer counts) on
//!   toy Cand A (all-`T4`) and Cand B (mixed `T8` layer 3) packs;
//! - Full forward parity against the CPU `f64` `twin` (dequantizing `hrq_w`/`hrq_s`/`hrq_su` in
//!   `f64` via `hrnax-ref`) across prefill and decode, verifying zero transposition, sign,
//!   shared-`su`, or gate/up interleaving bugs;
//! - Strict 0-ULP `decode == verify` row invariance (single-slot `M=1` vs `M=4`/`M=8` + branching
//!   `VerifyTree`, AND multi-slot `forward_batch`) for both Cand A and Cand B;
//! - Prefill vs decode consistency + native BF16 `VisionTower` + `RowPatch` forward.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use hrnax_ref::{PackOptions, QuantizationConfig};
use model_common::{Cx, Uploader};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::config::Config;
use model_inkling2::toypack::{toy_hrnax_config_json, write_toy_hrnax_pack};
use model_inkling2::tree::VerifyTree;
use model_inkling2::twin::{State as TwinState, TextConfig, Trace as TwinTrace, Twin, Variant};
use model_inkling2::vision::{Rgb, Tiles, VisionScratch, VisionTower, image_tokens, preprocess};
use model_inkling2::{BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts, RowPatch};
use ops::Ops;
use serde_json::{Value, json};

mod packkit;

use packkit::dequant_pack_to_twin;

const REAL_CONFIG: &str = include_str!("data/inkling2_config.json");

fn text_cfg(t8_layers: &[u32]) -> (Config, TextConfig) {
    let raw = toy_hrnax_config_json(t8_layers);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    (cfg, tc)
}

fn fresh_hrnax_cx() -> (Arc<MetalBackend>, Cx<MetalBackend>) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    (b, Cx::new(ops).with_hrnax(hrnax))
}

fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    out
}

fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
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

#[test]
fn hrnax_config_from_json_pins_real_inkling2_mini() {
    let base: Value = serde_json::from_str(REAL_CONFIG).unwrap();
    // Non-hrnax quant_method is refused by field name.
    let mut bad_q = base.clone();
    bad_q["quantization_config"]["quant_method"] = json!("other_quant");
    assert_eq!(
        Config::from_json(&bad_q.to_string()).unwrap_err().field(),
        "quantization_config.quant_method"
    );
    for t8 in [vec![], vec![20, 21, 22, 23]] {
        let mut v = base.clone();
        let qcfg = QuantizationConfig::from_options(&PackOptions {
            block_size: None,
            t8_expert_layers: t8,
            int8_embed: false,
        });
        v["quantization_config"] = serde_json::to_value(&qcfg).unwrap();
        let text = v.to_string();
        let c = Config::from_json_hrnax(&text).unwrap();
        assert_eq!(c.text.hidden_size, 2304);
        assert_eq!(c.text.num_hidden_layers, 24);
        assert_eq!(c.vision.num_hidden_layers, 23);

        // Changing any pinned geometry field is refused by name.
        v["text_config"]["hidden_size"] = json!(4096);
        assert_eq!(
            Config::from_json_hrnax(&v.to_string()).unwrap_err().field(),
            "text_config.hidden_size"
        );
    }
}

#[test]
fn hrnax_toy_pack_bill_matches_device_exact_cand_a_and_cand_b() {
    for (label, t8_layers) in [("cand_a", &[][..]), ("cand_b", &[3u32][..])] {
        let dir = tempfile::tempdir().unwrap();
        write_toy_hrnax_pack(dir.path(), 41, t8_layers).unwrap();
        let (cfg, tc) = text_cfg(t8_layers);
        let pack = HrnaxPack::open(dir.path()).unwrap();
        assert!(pack.admission().ok(), "{label}: {:?}", pack.summary());
        assert_eq!(pack.summary().t8_expert_banks, t8_layers.len() as u64);
        assert_eq!(pack.summary().t4_expert_banks, 4 - t8_layers.len() as u64);

        let params = BillParams {
            ctx: 512,
            slots: 2,
            kv_bits: 16,
            act_f32: false,
            vision: true,
            drafter: None,
            prefill_chunk: 2048,
        };
        let b = bill::bill_hrnax(&cfg, &tc, &pack, &params).unwrap();
        assert_eq!(b.total(), b.terms.iter().map(|t| t.bytes).sum::<u64>());
        assert!(bill::largest_buffer_hrnax(&pack) > 0);

        let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
        let (bk, cx) = fresh_hrnax_cx();
        let before_text = bk.memory();
        let model = Model::load(tc.clone(), &src, cx, ModelOpts::default()).unwrap();
        let after_text = bk.memory();

        let wt = b.term("weights.text").unwrap();
        assert_eq!(
            after_text.weights_bytes - before_text.weights_bytes,
            wt.exact,
            "{label}: text weights bytes mismatch"
        );
        assert_eq!(
            after_text.buffers - before_text.buffers,
            wt.buffers,
            "{label}: text weights buffer count mismatch"
        );
        assert!(model.head.is_hrnax(), "{label}: unembed must be HR-NAX");
        for l in &model.layers {
            assert!(l.moe.is_hrnax(), "{label} L{}: moe must be HR-NAX", l.index);
            assert!(
                l.q.is_hrnax()
                    && l.k.is_hrnax()
                    && l.v.is_hrnax()
                    && l.r.is_hrnax()
                    && l.gate.is_hrnax()
                    && l.o.is_hrnax()
            );
            assert!(!l.sink.is_hrnax());
        }

        // Vision tower loads as native BF16 plain linears matching `weights.vision` to the byte.
        let up_vis = Uploader::new(Arc::clone(&bk));
        let before_vis = bk.memory();
        let _vision = VisionTower::load(&cfg.vision, &src, &up_vis, &bk).unwrap();
        let after_vis = bk.memory();
        let wv = b.term("weights.vision").unwrap();
        assert_eq!(
            after_vis.weights_bytes - before_vis.weights_bytes,
            wv.exact,
            "{label}: vision weights bytes mismatch"
        );
        assert_eq!(
            after_vis.buffers - before_vis.buffers,
            wv.buffers,
            "{label}: vision weights buffer count mismatch"
        );

        // Boot decode-row pipeline pre-warming succeeds on both Cand A and Cand B.
        model.warm_decode_rows_pipelines().unwrap();
    }
}

#[test]
fn hrnax_full_forward_matches_cpu_f64_twin_cand_a_and_cand_b() {
    let ids = [200_000u32, 7, 19, 42, 13, 99];
    for (label, t8_layers) in [("cand_a", &[][..]), ("cand_b", &[3u32][..])] {
        let dir = tempfile::tempdir().unwrap();
        write_toy_hrnax_pack(dir.path(), 77, t8_layers).unwrap();
        let (cfg, tc) = text_cfg(t8_layers);
        let pack = HrnaxPack::open(dir.path()).unwrap();
        let twin_w = dequant_pack_to_twin(&tc, &pack);
        let tw = Twin {
            cfg: &tc,
            w: &twin_w,
            variant: Variant::default(),
        };
        let mut st = TwinState::new(&tc);
        let mut ttr = TwinTrace::default();
        let twin_logits = tw.forward(&mut st, &ids, &mut ttr);
        let twin_flat: Vec<f32> = twin_logits.iter().flatten().map(|&x| x as f32).collect();

        let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
        let (bk, cx) = fresh_hrnax_cx();
        // Use F32 KV store so we verify the HR-NAX linear/MoE/rotation math directly without BF16 KV drift.
        let model = Model::load(
            tc.clone(),
            &src,
            cx.clone(),
            ModelOpts {
                kv: Elem::F32,
                ..ModelOpts::default()
            },
        )
        .unwrap();

        // 1. Prefill parity vs f64 twin.
        let mut slot_p = model.new_slot(64).unwrap();
        cx.start_trace();
        let vp = model
            .prefill(&mut slot_p, &Input::text(&ids), Logits::All, None)
            .unwrap()
            .unwrap();
        let tr_p = cx.take_trace().unwrap();
        let got_p = read_f32(&bk, &vp);
        let rrms_p = rel_rms(&got_p, &twin_flat);

        // Check every visit output against the f64 twin!
        let nv = tc.visits().len();
        let mut worst_visit_p = 0.0f64;
        for v in 0..nv {
            let key = format!("v{v}.out");
            let g = read_f32(&bk, tr_p.view(&key));
            let w = ttr.get(&key).unwrap();
            worst_visit_p = worst_visit_p.max(rel_rms(&g, w));
        }

        // 2. Decode (1 token at a time) parity vs f64 twin.
        let mut slot_d = model.new_slot(64).unwrap();
        let mut got_d = Vec::with_capacity(twin_flat.len());
        for &tok in &ids {
            let vd = model.decode(&mut slot_d, &[tok]).unwrap();
            got_d.extend(read_f32(&bk, &vd));
        }
        let rrms_d = rel_rms(&got_d, &twin_flat);

        eprintln!(
            "HR-NAX {label} vs f64 twin: prefill logits rel_rms={rrms_p:.3e} (worst visit={worst_visit_p:.3e}), decode logits rel_rms={rrms_d:.3e}"
        );
        assert!(
            rrms_p < 5e-3,
            "{label}: prefill logits rel_rms {rrms_p:.3e} too large vs f64 twin"
        );
        assert!(
            rrms_d < 5e-3,
            "{label}: decode logits rel_rms {rrms_d:.3e} too large vs f64 twin"
        );
        assert!(
            worst_visit_p < 5e-3,
            "{label}: worst visit out rel_rms {worst_visit_p:.3e} too large vs f64 twin"
        );

        // Check argmax on every row matches f64 twin!
        let vlen = tc.unpadded_vocab;
        for r in 0..ids.len() {
            let am_t = ops::cpu::argmax(&twin_flat[r * vlen..(r + 1) * vlen], 1, vlen)[0];
            let am_p = ops::cpu::argmax(&got_p[r * vlen..(r + 1) * vlen], 1, vlen)[0];
            let am_d = ops::cpu::argmax(&got_d[r * vlen..(r + 1) * vlen], 1, vlen)[0];
            assert_eq!(am_p, am_t, "{label} row {r}: prefill argmax != twin");
            assert_eq!(am_d, am_t, "{label} row {r}: decode argmax != twin");
        }
    }
}

#[test]
fn hrnax_decode_verify_strict_0_ulp_row_invariance_single_and_multi_slot() {
    let prompt_a = [200_000u32, 11, 23, 37, 51, 67, 83];
    let prompt_b = [200_000u32, 9, 17, 29, 41];
    let tail_a = [101u32, 102, 103, 104, 105, 106, 107, 108];
    let tail_b = [201u32, 202, 203, 204];

    for (label, t8_layers) in [("cand_a", &[][..]), ("cand_b", &[3u32][..])] {
        let dir = tempfile::tempdir().unwrap();
        write_toy_hrnax_pack(dir.path(), 53, t8_layers).unwrap();
        let (cfg, tc) = text_cfg(t8_layers);
        let pack = HrnaxPack::open(dir.path()).unwrap();
        let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
        let (bk, cx) = fresh_hrnax_cx();
        let model = Model::load(tc.clone(), &src, cx, ModelOpts::default()).unwrap();

        // 1. Single-slot reference: M=1 sequential decode.
        let mut s1 = model.new_slot(64).unwrap();
        model
            .prefill(&mut s1, &Input::text(&prompt_a), Logits::None, None)
            .unwrap();
        let mut want_rows = Vec::new();
        for &tok in &tail_a {
            let v = model.decode(&mut s1, &[tok]).unwrap();
            want_rows.push(read_bytes(&bk, &v));
        }
        let want_snap = s1.snapshot(bk.as_ref()).unwrap();

        // Compare against M=4 (two chunks of 4) and M=8 (one chunk of 8): strict 0-ULP!
        for step_m in [4usize, 8usize] {
            let mut sm = model.new_slot(64).unwrap();
            model
                .prefill(&mut sm, &Input::text(&prompt_a), Logits::None, None)
                .unwrap();
            let mut got_rows = Vec::new();
            for chunk in tail_a.chunks(step_m) {
                let v = model.decode(&mut sm, chunk).unwrap();
                let raw = read_bytes(&bk, &v);
                let row_b = raw.len() / chunk.len();
                got_rows.extend(raw.chunks(row_b).map(<[u8]>::to_vec));
            }
            assert_eq!(
                got_rows, want_rows,
                "{label}: M={step_m} decode logits must be 0-ULP byte-identical to M=1"
            );
            assert_eq!(
                sm.snapshot(bk.as_ref()).unwrap(),
                want_snap,
                "{label}: M={step_m} state must be 0-ULP byte-identical to M=1"
            );
        }

        // 2. Branching 8-row VerifyTree (`[R, 0, 1, 2, 0, 4, 1, 6]`): every node byte-identical to M=1 path.
        const R: u32 = u32::MAX;
        let parents = [R, 0, 1, 2, 0, 4, 1, 6];
        let tree = VerifyTree::from_parents(&parents).unwrap();
        let mut st = model.new_slot(64).unwrap();
        model
            .prefill(&mut st, &Input::text(&prompt_a), Logits::None, None)
            .unwrap();
        let (tv, tam, _, _) = model
            .step_tree_with_topk(&mut st, &Input::text(&tail_a), Some(&tree), None)
            .unwrap();
        let tree_raw = read_bytes(&bk, &tv);
        let row_b = tree_raw.len() / tail_a.len();
        for leaf in [3usize, 5, 7] {
            let mut path = Vec::new();
            let mut cur = leaf;
            loop {
                path.push(cur);
                if parents[cur] == R {
                    break;
                }
                cur = parents[cur] as usize;
            }
            path.reverse();
            let mut sref = model.new_slot(64).unwrap();
            model
                .prefill(&mut sref, &Input::text(&prompt_a), Logits::None, None)
                .unwrap();
            for &node in &path {
                let rv = model.decode(&mut sref, &[tail_a[node]]).unwrap();
                let ref_b = read_bytes(&bk, &rv);
                assert_eq!(
                    &tree_raw[node * row_b..(node + 1) * row_b],
                    ref_b.as_slice(),
                    "{label}: tree node {node} logits differ from M=1"
                );
                let ref_f = host::decode_f32(Elem::F32, &ref_b);
                let want_am = ops::cpu::argmax(&ref_f, 1, ref_f.len())[0];
                assert_eq!(tam[node], want_am, "{label}: tree node {node} argmax");
            }
        }

        // 3. Multi-slot `forward_batch`: 2 concurrent slots batched (`4 + 4 = 8` rows) vs individual slots -> 0 ULP!
        let mut sa_ind = model.new_slot(64).unwrap();
        let mut sb_ind = model.new_slot(64).unwrap();
        model
            .prefill(&mut sa_ind, &Input::text(&prompt_a), Logits::None, None)
            .unwrap();
        model
            .prefill(&mut sb_ind, &Input::text(&prompt_b), Logits::None, None)
            .unwrap();
        let (la_ind, ama_ind, tka_ind, ka_ind) =
            model.decode_with_topk(&mut sa_ind, &tail_a[..4]).unwrap();
        let (lb_ind, amb_ind, tkb_ind, kb_ind) =
            model.decode_with_topk(&mut sb_ind, &tail_b).unwrap();
        let bytes_a_ind = read_bytes(&bk, &la_ind);
        let bytes_b_ind = read_bytes(&bk, &lb_ind);

        let mut sa_bat = model.new_slot(64).unwrap();
        let mut sb_bat = model.new_slot(64).unwrap();
        model
            .prefill(&mut sa_bat, &Input::text(&prompt_a), Logits::None, None)
            .unwrap();
        model
            .prefill(&mut sb_bat, &Input::text(&prompt_b), Logits::None, None)
            .unwrap();
        let mut items = [
            BatchSlotIn {
                slot: &mut sa_bat,
                ids: &tail_a[..4],
                tree: None,
                taps: None,
            },
            BatchSlotIn {
                slot: &mut sb_bat,
                ids: &tail_b,
                tree: None,
                taps: None,
            },
        ];
        let outs = model.decode_batch_with_topk(&mut items).unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(
            read_bytes(&bk, &outs[0].0),
            bytes_a_ind,
            "{label}: multi-slot batch slot A logits must be 0-ULP byte-identical"
        );
        assert_eq!(
            read_bytes(&bk, &outs[1].0),
            bytes_b_ind,
            "{label}: multi-slot batch slot B logits must be 0-ULP byte-identical"
        );
        assert_eq!(
            (&outs[0].1, &outs[0].2, outs[0].3),
            (&ama_ind, &tka_ind, ka_ind)
        );
        assert_eq!(
            (&outs[1].1, &outs[1].2, outs[1].3),
            (&amb_ind, &tkb_ind, kb_ind)
        );
    }
}

#[test]
fn hrnax_prefill_vs_decode_and_bf16_vision_row_patch() {
    let seq = [200_000u32, 12, 34, 56, 78, 90, 111, 222, 333, 444];
    for (label, t8_layers) in [("cand_a", &[][..]), ("cand_b", &[3u32][..])] {
        let dir = tempfile::tempdir().unwrap();
        write_toy_hrnax_pack(dir.path(), 61, t8_layers).unwrap();
        let (cfg, tc) = text_cfg(t8_layers);
        let pack = HrnaxPack::open(dir.path()).unwrap();
        let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
        let (bk, cx) = fresh_hrnax_cx();
        let model = Model::load(tc.clone(), &src, cx.clone(), ModelOpts::default()).unwrap();

        // 1. Prefill vs Decode consistency on the same sequence.
        let mut sp = model.new_slot(64).unwrap();
        let vp = model
            .prefill(&mut sp, &Input::text(&seq), Logits::All, None)
            .unwrap()
            .unwrap();
        let lp = read_f32(&bk, &vp);

        let mut sd = model.new_slot(64).unwrap();
        let mut ld = Vec::with_capacity(lp.len());
        for &tok in &seq {
            let vd = model.decode(&mut sd, &[tok]).unwrap();
            ld.extend(read_f32(&bk, &vd));
        }
        let rrms = rel_rms(&ld, &lp);
        eprintln!("HR-NAX {label} prefill vs decode: rel_rms={rrms:.3e}");
        assert!(rrms < 1e-2, "{label}: prefill vs decode rel_rms={rrms:.3e}");
        let vlen = tc.unpadded_vocab;
        for r in 0..seq.len() {
            let am_p = ops::cpu::argmax(&lp[r * vlen..(r + 1) * vlen], 1, vlen)[0];
            let am_d = ops::cpu::argmax(&ld[r * vlen..(r + 1) * vlen], 1, vlen)[0];
            assert_eq!(
                am_p, am_d,
                "{label} row {r}: prefill vs decode argmax differ"
            );
        }

        // 2. Native BF16 VisionTower forward + RowPatch into HR-NAX text model.
        let up_vis = Uploader::new(Arc::clone(&bk));
        let vision = VisionTower::load(&cfg.vision, &src, &up_vis, &bk).unwrap();
        let side = 40u32;
        let rgb = Rgb {
            height: side,
            width: side,
            data: (0..(side * side * 3) as usize)
                .map(|i| ((i * 29 + 17) & 0xFF) as u8)
                .collect(),
        };
        let px = preprocess(&rgb);
        let n_img_toks = image_tokens(side, side);
        assert_eq!(px.tokens(), n_img_toks);
        let ws = VisionScratch::new(&bk, &vision.cfg, n_img_toks, Tiles::default()).unwrap();
        let out_elems = u64::from(n_img_toks) * u64::from(vision.cfg.text_hidden_size);
        let img_out = View::new(
            bk.alloc(out_elems * 4, BufKind::Scratch).unwrap(),
            Elem::F32,
            out_elems,
        );
        vision.encode(&cx, &ws, &px, &img_out, None).unwrap();
        let img_vals = read_f32(&bk, &img_out);
        assert!(
            img_vals.iter().all(|x| x.is_finite()) && img_vals.iter().any(|&x| x != 0.0),
            "{label}: vision output invalid"
        );

        let mut prompt_ids = vec![200_000u32];
        prompt_ids.extend(std::iter::repeat_n(200_054u32, n_img_toks as usize));
        prompt_ids.push(7);
        let mut s_patched = model.new_slot(64).unwrap();
        let patches = [RowPatch {
            at: 1,
            rows: &img_out,
        }];
        let v_patched = model
            .prefill(
                &mut s_patched,
                &Input {
                    ids: &prompt_ids,
                    patches: &patches,
                },
                Logits::Last,
                None,
            )
            .unwrap()
            .unwrap();
        let l_patched = read_f32(&bk, &v_patched);
        assert!(l_patched.iter().all(|x| x.is_finite()));

        let mut s_plain = model.new_slot(64).unwrap();
        let v_plain = model
            .prefill(&mut s_plain, &Input::text(&prompt_ids), Logits::Last, None)
            .unwrap()
            .unwrap();
        let l_plain = read_f32(&bk, &v_plain);
        assert_ne!(l_patched, l_plain, "{label}: RowPatch had no effect");
    }
}
