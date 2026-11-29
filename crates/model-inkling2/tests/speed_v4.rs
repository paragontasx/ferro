//! S3 end-to-end verification for `hrnax-v4` (`SpeedV1-v4`: `T8`/`T4` attention, all-`T4` experts,
//! `ZipfT8T4` unembed head under `model.llm.unembed`, default `F16` KV + `F16` acts) plus S3
//! kernel/fusion edge cases (`can_combine_hfull` across `nch = 1, 4, 32`).

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::HrnaxPack;
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::Cx;
use model_inkling2::attend::{
    AttnIn, Geometry, KvSrc, can_combine_hfull, decode, decode_with_hfull,
};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::config::Config;
use model_inkling2::toypack::{
    toy_hrnax_v4_config_json, toy_speed_v4_layout, write_toy_hrnax_v4_pack,
};
use model_inkling2::tree::VerifyTree;
use model_inkling2::twin::{State as TwinState, TextConfig, Trace as TwinTrace, Twin, Variant};
use model_inkling2::{BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts};
use ops::Ops;
use serde_json::Value;

mod packkit;

use packkit::dequant_pack_to_twin;

fn text_cfg_v4() -> (Config, TextConfig) {
    let raw = toy_hrnax_v4_config_json(&toy_speed_v4_layout());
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
fn speed_v4_toy_pack_admits_loads_and_bills_exact() {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 53, &layout).unwrap();
    let (cfg, tc) = text_cfg_v4();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    assert!(pack.summary().zipf_head);
    assert_eq!(pack.summary().zipf_head_t8_rows, 128);
    assert_eq!(pack.summary().dense_groups, 24);
    assert_eq!(pack.summary().t4_expert_banks, 4);

    let default_opts = ModelOpts::default_for_pack(&pack);
    assert_eq!(default_opts.kv, Elem::F16);
    assert_eq!(default_opts.act, Elem::F16);

    let params = BillParams {
        ctx: 512,
        slots: 2,
        kv_bits: 16,
        act_f32: false,
        vision: true,
        drafter: None,
        prefill_chunk: 2048,
    };
    let b = bill::bill_hrnax_elem(&cfg, &tc, &pack, &params, default_opts.kv).unwrap();
    assert_eq!(b.total(), b.terms.iter().map(|t| t.bytes).sum::<u64>());

    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let (bk, cx) = fresh_hrnax_cx();
    let before = bk.memory();
    let model = Model::load(tc, &src, cx, default_opts).unwrap();
    let after = bk.memory();

    let wt = b.term("weights.text").unwrap();
    assert_eq!(after.weights_bytes - before.weights_bytes, wt.exact);
    assert_eq!(after.buffers - before.buffers, wt.buffers);
    assert!(matches!(model.head, model_common::Linear::Zipf(_)));
    assert!(model.layers[3].q.is_hrnax());
    model.warm_decode_rows_pipelines().unwrap();
}

#[test]
fn speed_v4_matches_f64_twin_prefill_and_decode() {
    let ids = [200_000u32, 7, 19, 42, 13, 99];
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 77, &layout).unwrap();
    let (cfg, tc) = text_cfg_v4();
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
    // F32 KV isolates HR-NAX T4 attn + Zipf head + T4 experts cleanly against f64 twin.
    let model = Model::load(
        tc.clone(),
        &src,
        cx.clone(),
        ModelOpts {
            kv: Elem::F32,
            act: Elem::F16,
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
    for v in 0..tc.visits().len() {
        let key = format!("v{v}.out");
        let g = read_f32(&bk, tr_p.view(&key));
        let w = ttr.get(&key).unwrap();
        let r = rel_rms(&g, w);
        assert!(r < 4e-3, "prefill visit {v} rel_rms {r} too large");
    }
    assert!(rrms_p < 5e-3, "prefill logits rel_rms {rrms_p} too large");

    // 2. Decode parity vs f64 twin (`Logits::All`, fused Zipf head + T4 attn wave).
    let mut slot_d = model.new_slot(64).unwrap();
    let _ = model
        .prefill(&mut slot_d, &Input::text(&ids[..4]), Logits::Last, None)
        .unwrap();
    let vd = model
        .step(&mut slot_d, &Input::text(&ids[4..]), None)
        .unwrap();
    let got_d = read_f32(&bk, &vd);
    let want_d: Vec<f32> = twin_logits[4..]
        .iter()
        .flatten()
        .map(|&x| x as f32)
        .collect();
    let rrms_d = rel_rms(&got_d, &want_d);
    assert!(rrms_d < 5e-3, "decode logits rel_rms {rrms_d} too large");

    // 3. F16 KV vs F32 KV close parity.
    let model_f16 = Model::load(tc, &src, cx, ModelOpts::default_for_pack(&pack)).unwrap();
    let mut slot_f16 = model_f16.new_slot(64).unwrap();
    let _ = model_f16
        .prefill(&mut slot_f16, &Input::text(&ids[..4]), Logits::Last, None)
        .unwrap();
    let vd16 = model_f16
        .step(&mut slot_f16, &Input::text(&ids[4..]), None)
        .unwrap();
    let got_d16 = read_f32(&bk, &vd16);
    let r16 = rel_rms(&got_d16, &want_d);
    assert!(r16 < 1e-2, "F16 KV decode rel_rms {r16} too large");
}

#[test]
fn speed_v4_strict_0_ulp_decode_verify_tree_multi_slot_and_prefill_chunk_invariance() {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_speed_v4_layout();
    write_toy_hrnax_v4_pack(dir.path(), 91, &layout).unwrap();
    let (cfg, tc) = text_cfg_v4();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let (bk, cx) = fresh_hrnax_cx();
    let model = Model::load(tc, &src, cx, ModelOpts::default_for_pack(&pack)).unwrap();
    model.warm_decode_rows_pipelines().unwrap();

    let kv = 200_064u32;
    let prompt: Vec<u32> = (0..18u32).map(|i| 10 + ((i * 37) % 190_000)).collect();

    // 1. 1-row sequential decode baseline (`M = 1`).
    let mut s1 = model.new_slot(128).unwrap();
    let _ = model
        .prefill(&mut s1, &Input::text(&prompt[..10]), Logits::None, None)
        .unwrap();
    let mut seq1_bytes = Vec::new();
    for &t in &prompt[10..] {
        let v = model.step(&mut s1, &Input::text(&[t]), None).unwrap();
        seq1_bytes.extend_from_slice(&read_bytes(&bk, &v));
        model.commit(&mut s1, 1).unwrap();
    }

    // 2. 8-row decode (`M = 8`) must be bit-identical (0 ULP) to sequential `M = 1`.
    let mut s8 = model.new_slot(128).unwrap();
    let _ = model
        .prefill(&mut s8, &Input::text(&prompt[..10]), Logits::None, None)
        .unwrap();
    let v8 = model
        .step(&mut s8, &Input::text(&prompt[10..]), None)
        .unwrap();
    assert_eq!(read_bytes(&bk, &v8), seq1_bytes, "M=8 != M=1 0-ULP");

    // 3. 16-row chain VerifyTree must match `M = 1` bit-for-bit (`M=16 == M=1`).
    let draft16: Vec<u32> = (0..16u32).map(|i| 100 + i * 7).collect();
    let mut s1_16 = model.new_slot(128).unwrap();
    let _ = model
        .prefill(&mut s1_16, &Input::text(&prompt[..10]), Logits::None, None)
        .unwrap();
    let mut seq16_bytes = Vec::new();
    for &t in &draft16 {
        let v = model.step(&mut s1_16, &Input::text(&[t]), None).unwrap();
        seq16_bytes.extend_from_slice(&read_bytes(&bk, &v));
        model.commit(&mut s1_16, 1).unwrap();
    }
    let parents: Vec<u32> = std::iter::once(u32::MAX).chain(0..15u32).collect();
    let tree = VerifyTree::from_parents(&parents).unwrap();
    let mut stree = model.new_slot(128).unwrap();
    let _ = model
        .prefill(&mut stree, &Input::text(&prompt[..10]), Logits::None, None)
        .unwrap();
    let (vtree, _, _, _) = model
        .step_tree_with_topk(&mut stree, &Input::text(&draft16), Some(&tree), None)
        .unwrap();
    assert_eq!(
        read_bytes(&bk, &vtree),
        seq16_bytes,
        "VerifyTree M=16 != sequential M=1 0-ULP"
    );

    // 4. Multi-slot decode batching bit-identical to independent single-slot decode.
    let mut ind_b = model.new_slot(128).unwrap();
    let _ = model
        .prefill(&mut ind_b, &Input::text(&prompt[..12]), Logits::None, None)
        .unwrap();
    let ind_b_out = model
        .step(&mut ind_b, &Input::text(&prompt[12..18]), None)
        .unwrap();
    let ind_b_bytes = read_bytes(&bk, &ind_b_out);

    let mut ms_a = model.new_slot(128).unwrap();
    let mut ms_b = model.new_slot(128).unwrap();
    let _ = model
        .prefill(&mut ms_a, &Input::text(&prompt[..10]), Logits::None, None)
        .unwrap();
    let _ = model
        .prefill(&mut ms_b, &Input::text(&prompt[..12]), Logits::None, None)
        .unwrap();
    let mut items = [
        BatchSlotIn {
            slot: &mut ms_a,
            ids: &prompt[10..12],
            tree: None,
            taps: None,
        },
        BatchSlotIn {
            slot: &mut ms_b,
            ids: &prompt[12..18],
            tree: None,
            taps: None,
        },
    ];
    let outs = model.decode_batch_with_topk(&mut items).unwrap();
    let row_b = (model.cfg.unpadded_vocab * 4) as usize;
    assert_eq!(read_bytes(&bk, &outs[0].0), seq1_bytes[..2 * row_b]);
    assert_eq!(read_bytes(&bk, &outs[1].0), ind_b_bytes);
    let _ = kv;

    // 5. Prefill chunk invariance: single 18-token prefill == (5, 7, 6) chunked prefill 0-ULP.
    let mut sa = model.new_slot(64).unwrap();
    let la = model
        .prefill(&mut sa, &Input::text(&prompt), Logits::Last, None)
        .unwrap()
        .unwrap();
    let mut sb = model.new_slot(64).unwrap();
    let _ = model
        .prefill(&mut sb, &Input::text(&prompt[..5]), Logits::None, None)
        .unwrap();
    let _ = model
        .prefill(&mut sb, &Input::text(&prompt[5..12]), Logits::None, None)
        .unwrap();
    let lb = model
        .prefill(&mut sb, &Input::text(&prompt[12..]), Logits::Last, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        read_bytes(&bk, &la),
        read_bytes(&bk, &lb),
        "prefill chunking must remain 0-ULP bit-identical"
    );
}

#[test]
fn combine_hfull_matches_unfused_decode_at_nch_1_4_32() {
    let b = metal().expect("metal backend");
    let pool = ScratchPool::fine();
    let ops = Arc::new(Ops::new(Arc::new(b), pool.clone()).unwrap());
    let kit = model_inkling2::gpu::Kit::new(ops);
    let g = Geometry::inkling2_mini(false);
    let rows = 4u32;
    let hq = g.hq;
    let hkv = g.hkv;
    let hd = g.hd;
    let dr = g.dr;
    let k_dim = hq * hd;

    let rng_vals = |seed: u64, n: usize, scale: f32| -> Vec<f32> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
                (((x >> 40) as f32 / (1u64 << 23) as f32) - 1.0) * scale
            })
            .collect()
    };
    let mk_f32 = |seed: u64, len: usize, scale: f32| {
        let vals = rng_vals(seed, len, scale);
        let bytes = host::encode_f32(Elem::F32, &vals);
        let buf = kit
            .ops
            .backend()
            .alloc((len * 4) as u64, gpu_rt::BufKind::Weights)
            .unwrap();
        kit.ops.backend().write(&buf, 0, &bytes).unwrap();
        View::new(buf, Elem::F32, len as u64)
    };
    let mk_f16 = |seed: u64, len: usize, scale: f32| {
        let vals = rng_vals(seed, len, scale);
        let bytes = host::encode_f32(Elem::F16, &vals);
        let buf = kit
            .ops
            .backend()
            .alloc((len * 2) as u64, gpu_rt::BufKind::Weights)
            .unwrap();
        kit.ops.backend().write(&buf, 0, &bytes).unwrap();
        View::new(buf, Elem::F16, len as u64)
    };

    for nch_pos0 in [100u32, 800u32, 8000u32] {
        assert!(can_combine_hfull(&g, nch_pos0, rows, None));
        let cap = nch_pos0 + rows + 16;
        let kv_len = cap as usize * (hkv * hd) as usize;
        let src = KvSrc {
            k: mk_f16(1 + u64::from(nch_pos0), kv_len, 0.25),
            v: mk_f16(2 + u64::from(nch_pos0), kv_len, 0.25),
            cap,
            origin: 0,
            scales: None,
        };
        let q = mk_f32(3, (rows * k_dim) as usize, 0.3);
        let r = mk_f32(4, (rows * hq * dr) as usize, 0.3);
        let relp = mk_f32(5, (dr * g.rel_len) as usize, 0.1);
        let sink = mk_f32(6, (rows * hq) as usize, 0.5);
        let gate = mk_f32(7, (rows * k_dim) as usize, 0.4);
        let su_inv = mk_f16(8, k_dim as usize, 1.0);
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: Some(&gate),
        };

        let hrnax = HrnaxKernels::new_with_pool(
            Arc::clone(kit.ops.backend()),
            HrnaxKernelOpts::default(),
            pool.clone(),
        )
        .unwrap();
        let o_ref_buf = kit
            .ops
            .backend()
            .alloc(u64::from(rows * k_dim) * 4, gpu_rt::BufKind::Scratch)
            .unwrap();
        let o_ref = View::new(o_ref_buf, Elem::F32, u64::from(rows * k_dim));
        let xr_ref = View::new(
            kit.ops
                .backend()
                .alloc(u64::from(rows * k_dim) * 2, gpu_rt::BufKind::Scratch)
                .unwrap(),
            Elem::F16,
            u64::from(rows * k_dim),
        );
        let c_ref = View::new(
            kit.ops
                .backend()
                .alloc(u64::from(rows) * 4, gpu_rt::BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            u64::from(rows),
        );
        let xr_fused = View::new(
            kit.ops
                .backend()
                .alloc(u64::from(rows * k_dim) * 2, gpu_rt::BufKind::Scratch)
                .unwrap(),
            Elem::F16,
            u64::from(rows * k_dim),
        );
        let c_fused = View::new(
            kit.ops
                .backend()
                .alloc(u64::from(rows) * 4, gpu_rt::BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            u64::from(rows),
        );

        let mut b = kit.ops.backend().begin();
        decode(&kit, &mut b, &g, &src, &inp, nch_pos0, rows, &o_ref).unwrap();
        hrnax
            .hfull_only(&mut b, &o_ref, &su_inv, rows, k_dim, &xr_ref, &c_ref)
            .unwrap();
        decode_with_hfull(
            &kit, &mut b, &g, &src, &inp, nch_pos0, rows, None, &su_inv, &xr_fused, &c_fused,
        )
        .unwrap();
        let t = kit.ops.backend().commit(b);
        kit.ops.backend().wait(t).unwrap();

        let bk = kit.ops.backend();
        assert_eq!(
            read_bytes(bk, &xr_ref),
            read_bytes(bk, &xr_fused),
            "pos0={nch_pos0} x_rot"
        );
        assert_eq!(
            read_bytes(bk, &c_ref),
            read_bytes(bk, &c_fused),
            "pos0={nch_pos0} c_out"
        );
    }
}
