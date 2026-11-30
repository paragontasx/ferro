//! Plan N Option A (`hrnax-n-f32-wiring`): full end-to-end FP32 activations + FP32 KV cache on a
//! toy `hrnax-v3` N1 pack (all 4 layers exact BF16 attention, L0–L1 NVFP4, L2 MXFP8 normal 2-plane
//! half, L3 MXFP8 wide 3-plane bfloat, T8 head):
//! - `ModelOpts::default_for_pack` selects `(F32, F32)` on N1 packs and `(BF16, F16)` on N0/Q1;
//! - `bill_hrnax` with `kv_bits = 32` matches allocated weight and F32 slot/checkpoint bytes;
//! - full forward vs the CPU `f64` twin: every visit's `mlp`/`out` stays near FP32 machine noise
//!   (orders of magnitude tighter than F16/BF16), with near-zero KLD and 100% top-1 agreement;
//! - strict 0-ULP decode == verify (`M=1..=16`, branching `VerifyTree`, multi-slot batch);
//! - prefill chunks byte-equal however split, and `2,048` rows vs `4 × 512`.

#![cfg(target_os = "macos")]

mod packkit;

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::{AttnTier, HrnaxPack};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::{Cx, Linear};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::config::Config;
use model_inkling2::toypack::{toy_hrnax_v3_config_json, toy_n0_layout, write_toy_hrnax_v3_pack};
use model_inkling2::tree::VerifyTree;
use model_inkling2::twin::{State as TwinState, TextConfig, Trace as TwinTrace, Twin, Variant};
use model_inkling2::{BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts, Slot};
use ops::Ops;
use serde_json::Value;

type B = MetalBackend;

/// Layer 3 has wide MXFP8 rows (span > 15 -> 3-plane bfloat); layers 0..=2 use 2-plane half.
const WIDE: [u32; 1] = [3];

fn all_bf16_n1_layout() -> hrnax_format::V3Layout {
    let mut l = toy_n0_layout();
    l.attn_tiers.fill(AttnTier::Bf16);
    l
}

struct Toy {
    _dir: tempfile::TempDir,
    pack: HrnaxPack,
    cfg: Config,
    tc: TextConfig,
}

fn toy_with_layout(seed: u64, layout: &hrnax_format::V3Layout) -> Toy {
    let dir = tempfile::tempdir().unwrap();
    write_toy_hrnax_v3_pack(dir.path(), seed, layout, &WIDE).unwrap();
    let raw = toy_hrnax_v3_config_json(layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());
    Toy {
        _dir: dir,
        pack,
        cfg,
        tc,
    }
}

fn toy_n1(seed: u64) -> Toy {
    toy_with_layout(seed, &all_bf16_n1_layout())
}

fn fresh_cx() -> (Arc<B>, Cx<B>) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    (b, Cx::new(ops).with_hrnax(hrnax))
}

impl Toy {
    fn src(&self) -> HrnaxPackSource<'_> {
        HrnaxPackSource::new(&self.cfg, &self.pack).unwrap()
    }

    fn model(&self, cx: Cx<B>, opts: ModelOpts) -> Model<B> {
        Model::load(self.tc.clone(), &self.src(), cx, opts).unwrap()
    }

    fn twin_weights(&self) -> model_inkling2::twin::Weights {
        packkit::dequant_pack_to_twin(&self.tc, &self.pack)
    }
}

fn read_bytes(b: &B, v: &View<B>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    out
}

fn read_f32(b: &B, v: &View<B>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want) {
        let (x, y) = (f64::from(x), f64::from(y));
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

fn row_kl(ref_logits: &[f32], test_logits: &[f32]) -> f64 {
    assert_eq!(ref_logits.len(), test_logits.len());
    let max_p = ref_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let max_q = test_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let log_zp = ref_logits
        .iter()
        .map(|&x| (f64::from(x) - max_p).exp())
        .sum::<f64>()
        .ln();
    let log_zq = test_logits
        .iter()
        .map(|&x| (f64::from(x) - max_q).exp())
        .sum::<f64>()
        .ln();
    let mut kl = 0.0f64;
    for (&r, &t) in ref_logits.iter().zip(test_logits) {
        let lp = f64::from(r) - max_p - log_zp;
        let lq = f64::from(t) - max_q - log_zq;
        let p = lp.exp();
        if p > 0.0 {
            kl += p * (lp - lq);
        }
    }
    kl.max(0.0)
}

fn ids(seed: u64, n: usize, vocab: usize) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % vocab as u64) as u32
        })
        .collect()
}

fn prefill_rows(
    b: &B,
    m: &Model<B>,
    slot: &mut Slot<B>,
    ids: &[u32],
    chunk: usize,
) -> Vec<Vec<u8>> {
    let mut rows = Vec::new();
    for c in ids.chunks(chunk) {
        let v = m
            .prefill(slot, &Input::text(c), Logits::All, None)
            .unwrap()
            .unwrap();
        let raw = read_bytes(b, &v);
        let w = raw.len() / c.len();
        rows.extend(raw.chunks(w).map(<[u8]>::to_vec));
    }
    rows
}

#[test]
fn option_a_defaults_bill_and_layer_precision() {
    let n1 = toy_n1(101);
    let n0 = toy_with_layout(102, &toy_n0_layout());

    assert_eq!(
        ModelOpts::default_for_pack(&n1.pack),
        ModelOpts {
            kv: Elem::F32,
            act: Elem::F32,
        }
    );
    assert_eq!(
        ModelOpts::default_for_pack(&n0.pack),
        ModelOpts {
            kv: Elem::BF16,
            act: Elem::F16,
        }
    );

    let b16 = bill::bill_hrnax(
        &n1.cfg,
        &n1.tc,
        &n1.pack,
        &BillParams {
            ctx: 512,
            slots: 2,
            kv_bits: 16,
            act_f32: false,
            vision: true,
            drafter: None,
            prefill_chunk: 2048,
        },
    )
    .unwrap();
    let b32 = bill::bill_hrnax(
        &n1.cfg,
        &n1.tc,
        &n1.pack,
        &BillParams {
            ctx: 512,
            slots: 2,
            kv_bits: 32,
            act_f32: true,
            vision: true,
            drafter: None,
            prefill_chunk: 2048,
        },
    )
    .unwrap();
    assert_eq!(
        b32.term("kv.full").unwrap().bytes,
        2 * b16.term("kv.full").unwrap().bytes
    );
    assert_eq!(
        b32.term("kv.rings").unwrap().bytes,
        2 * b16.term("kv.rings").unwrap().bytes
    );
    assert_eq!(
        b32.term("kv.tails").unwrap().bytes,
        b16.term("kv.tails").unwrap().bytes
    );
    assert_eq!(b16.term("scratch.text").unwrap().bytes, bill::SCRATCH_TEXT);
    assert_eq!(
        b32.term("scratch.text").unwrap().bytes,
        bill::SCRATCH_TEXT_F32
    );
    let spec_bf16 = model_inkling2::state::store_spec(&n1.tc, 512, Elem::BF16).unwrap();
    let spec_f32 = model_inkling2::state::store_spec(&n1.tc, 512, Elem::F32).unwrap();
    assert_eq!(
        b16.term("checkpoints").unwrap().bytes,
        2 * bill::CKPT_KEEP_COMPACT * model_inkling2::ckpt::bytes(&spec_bf16)
    );
    assert_eq!(
        b32.term("checkpoints").unwrap().bytes,
        2 * bill::CKPT_KEEP * model_inkling2::ckpt::bytes(&spec_f32)
    );
    assert!(b32.term("kv.full").unwrap().note.contains("F32"));
    assert!(b32.term("kv.rings").unwrap().note.contains("F32"));
    // Q8 (8-bit KV) billing matches Elem::U8 store + checkpoints byte-for-byte.
    let p8 = BillParams {
        ctx: 512,
        slots: 2,
        kv_bits: 8,
        act_f32: false,
        vision: true,
        drafter: None,
        prefill_chunk: 2048,
    };
    let b8 = bill::bill_hrnax(&n1.cfg, &n1.tc, &n1.pack, &p8).unwrap();
    let b8_elem = bill::bill_hrnax_elem(&n1.cfg, &n1.tc, &n1.pack, &p8, Elem::U8).unwrap();
    assert_eq!(b8, b8_elem);
    assert!(b8.term("kv.full").unwrap().note.contains("Q8"));
    assert!(b8.term("kv.rings").unwrap().note.contains("BF16"));
    let spec_q8 = model_inkling2::state::store_spec(&n1.tc, 512, Elem::U8).unwrap();
    assert_eq!(b8.sum_of("kv."), 2 * spec_q8.bytes());
    assert_eq!(
        b8.term("checkpoints").unwrap().bytes,
        2 * bill::CKPT_KEEP_COMPACT * model_inkling2::ckpt::bytes(&spec_q8)
    );
    // Unsupported kv_bits still rejected.
    assert!(
        bill::bill_hrnax(
            &n1.cfg,
            &n1.tc,
            &n1.pack,
            &BillParams {
                ctx: 512,
                slots: 1,
                kv_bits: 4,
                act_f32: false,
                vision: false,
                drafter: None,
                prefill_chunk: 2048,
            },
        )
        .is_err()
    );

    // Load with Option A defaults and verify weight + slot byte parity and every layer's `act`.
    let (bk, cx) = fresh_cx();
    let before = bk.memory();
    let opts = ModelOpts::default_for_pack(&n1.pack);
    let m = n1.model(cx, opts);
    let after = bk.memory();
    let wt = b32.term("weights.text").unwrap();
    assert_eq!(after.weights_bytes - before.weights_bytes, wt.exact);
    assert_eq!(after.buffers - before.buffers, wt.buffers);
    for (l, layer) in m.layers.iter().enumerate() {
        assert_eq!(layer.native_act, Elem::F32, "layer {l} native_act");
        for (name, lin) in [
            ("q", &layer.q),
            ("k", &layer.k),
            ("v", &layer.v),
            ("r", &layer.r),
            ("o", &layer.o),
            ("gate", &layer.gate),
        ] {
            let Linear::Bf16(bf) = lin else {
                panic!("layer {l} {name}: expected Linear::Bf16");
            };
            assert_eq!(bf.act, Elem::F32, "layer {l} {name}: act must be F32");
        }
    }
    let slot = m.new_slot(512).unwrap();
    assert_eq!(slot.store.spec().elem, Elem::F32);
    assert_eq!(slot.bytes() * 2, b32.sum_of("kv."));
    m.warm_decode_rows_pipelines().unwrap();
}

#[test]
fn option_a_matches_f64_twin_much_tighter_than_f16_bf16() {
    let t = toy_n1(177);
    let seq = [200_000u32, 7, 19, 42, 13, 99, 1234, 55];
    let tw_w = t.twin_weights();
    let tw = Twin {
        cfg: &t.tc,
        w: &tw_w,
        variant: Variant::default(),
    };
    let mut st = TwinState::new(&t.tc);
    let mut ttr = TwinTrace::default();
    let twin_flat: Vec<f32> = tw
        .forward(&mut st, &seq, &mut ttr)
        .iter()
        .flatten()
        .map(|&x| x as f32)
        .collect();

    let eval_opts = |opts: ModelOpts| {
        let (bk, cx) = fresh_cx();
        let m = t.model(cx.clone(), opts);
        let mut sp = m.new_slot(64).unwrap();
        cx.start_trace();
        let vp = m
            .prefill(&mut sp, &Input::text(&seq), Logits::All, None)
            .unwrap()
            .unwrap();
        let tr = cx.take_trace().unwrap();
        let got_p = read_f32(&bk, &vp);
        let mut worst = (0.0f64, String::new());
        for v in 0..t.tc.visits().len() {
            for name in ["mlp", "out"] {
                let key = format!("v{v}.{name}");
                let r = rel_rms(&read_f32(&bk, tr.view(&key)), ttr.get(&key).unwrap());
                if r > worst.0 {
                    worst = (r, key);
                }
            }
        }
        let mut sd = m.new_slot(64).unwrap();
        let mut got_d = Vec::new();
        for &tok in &seq {
            got_d.extend(read_f32(&bk, &m.decode(&mut sd, &[tok]).unwrap()));
        }
        let vl = t.tc.unpadded_vocab;
        let mut kl_p = 0.0;
        let mut kl_d = 0.0;
        let mut top1_p = 0usize;
        let mut top1_d = 0usize;
        for r in 0..seq.len() {
            let ref_r = &twin_flat[r * vl..(r + 1) * vl];
            let gp = &got_p[r * vl..(r + 1) * vl];
            let gd = &got_d[r * vl..(r + 1) * vl];
            kl_p += row_kl(ref_r, gp);
            kl_d += row_kl(ref_r, gd);
            let aw = ops::cpu::argmax(ref_r, 1, vl)[0];
            if ops::cpu::argmax(gp, 1, vl)[0] == aw {
                top1_p += 1;
            }
            if ops::cpu::argmax(gd, 1, vl)[0] == aw {
                top1_d += 1;
            }
        }
        kl_p /= seq.len() as f64;
        kl_d /= seq.len() as f64;
        (
            rel_rms(&got_p, &twin_flat),
            rel_rms(&got_d, &twin_flat),
            rel_rms(&got_p, &got_d),
            worst,
            kl_p,
            kl_d,
            top1_p,
            top1_d,
        )
    };

    let opt_a = eval_opts(ModelOpts {
        kv: Elem::F32,
        act: Elem::F32,
    });
    let f16_bf16 = eval_opts(ModelOpts {
        kv: Elem::BF16,
        act: Elem::F16,
    });
    eprintln!(
        "Option A (F32/F32) vs f64 twin: prefill rel {:.3e} (kl {:.3e}, top1 {}/{}), decode rel {:.3e} (kl {:.3e}, top1 {}/{}), pf-vs-dec {:.3e}, worst visit {:.3e} ({})",
        opt_a.0,
        opt_a.4,
        opt_a.6,
        seq.len(),
        opt_a.1,
        opt_a.5,
        opt_a.7,
        seq.len(),
        opt_a.2,
        opt_a.3.0,
        opt_a.3.1,
    );
    eprintln!(
        "Legacy   (BF16/F16) vs f64 twin: prefill rel {:.3e} (kl {:.3e}, top1 {}/{}), decode rel {:.3e} (kl {:.3e}, top1 {}/{}), pf-vs-dec {:.3e}, worst visit {:.3e} ({})",
        f16_bf16.0,
        f16_bf16.4,
        f16_bf16.6,
        seq.len(),
        f16_bf16.1,
        f16_bf16.5,
        f16_bf16.7,
        seq.len(),
        f16_bf16.2,
        f16_bf16.3.0,
        f16_bf16.3.1,
    );

    // Every internal visit has zero F16/BF16 rounding: orders of magnitude tighter than F16/BF16.
    assert!(
        opt_a.3.0 < 5e-5,
        "Option A worst visit {:.3e} at {}",
        opt_a.3.0,
        opt_a.3.1
    );
    assert!(
        opt_a.3.0 * 10.0 < f16_bf16.3.0,
        "Option A visit error {:.3e} should be >10x tighter than F16/BF16 {:.3e}",
        opt_a.3.0,
        f16_bf16.3.0
    );
    assert!(
        opt_a.2 < 5e-4,
        "Option A prefill vs decode logits rel {:.3e}",
        opt_a.2
    );
    assert!(
        opt_a.4 < 1e-4 && opt_a.5 < 1e-4,
        "Option A KL too high: prefill {:.3e}, decode {:.3e}",
        opt_a.4,
        opt_a.5
    );
    assert!(
        opt_a.6 == seq.len() && opt_a.7 == seq.len(),
        "Option A top1: prefill {}/{}, decode {}/{}",
        opt_a.6,
        seq.len(),
        opt_a.7,
        seq.len()
    );
}

#[test]
fn option_a_decode_verify_strict_0_ulp_single_tree_and_multi_slot() {
    let t = toy_n1(153);
    let (bk, cx) = fresh_cx();
    let model = t.model(cx, ModelOpts::default_for_pack(&t.pack));
    let prompt_a = [200_000u32, 11, 23, 37, 51, 67, 83];
    let prompt_b = [200_000u32, 9, 17, 29, 41];
    let tail_a: Vec<u32> = (101..117).collect();
    let tail_b = [201u32, 202, 203, 204];

    let mut s1 = model.new_slot(64).unwrap();
    model
        .prefill(&mut s1, &Input::text(&prompt_a), Logits::None, None)
        .unwrap();
    let mut want_rows = Vec::new();
    for &tok in &tail_a {
        want_rows.push(read_bytes(&bk, &model.decode(&mut s1, &[tok]).unwrap()));
    }
    let want_snap = s1.snapshot(bk.as_ref()).unwrap();
    for step_m in [2usize, 3, 4, 8, 16] {
        let mut sm = model.new_slot(64).unwrap();
        model
            .prefill(&mut sm, &Input::text(&prompt_a), Logits::None, None)
            .unwrap();
        let mut got = Vec::new();
        for c in tail_a.chunks(step_m) {
            let raw = read_bytes(&bk, &model.decode(&mut sm, c).unwrap());
            let w = raw.len() / c.len();
            got.extend(raw.chunks(w).map(<[u8]>::to_vec));
        }
        assert_eq!(
            got, want_rows,
            "Option A M={step_m}: logits not 0-ULP equal to M=1"
        );
        assert_eq!(
            sm.snapshot(bk.as_ref()).unwrap(),
            want_snap,
            "Option A M={step_m}: state not 0-ULP equal to M=1"
        );
    }

    // Branching tree verify.
    const R: u32 = u32::MAX;
    let parents = [R, 0, 1, 2, 0, 4, 1, 6];
    let tree = VerifyTree::from_parents(&parents).unwrap();
    let mut st = model.new_slot(64).unwrap();
    model
        .prefill(&mut st, &Input::text(&prompt_a), Logits::None, None)
        .unwrap();
    let (tv, tam, _, _) = model
        .step_tree_with_topk(&mut st, &Input::text(&tail_a[..8]), Some(&tree), None)
        .unwrap();
    let tree_raw = read_bytes(&bk, &tv);
    let row_b = tree_raw.len() / 8;
    for leaf in [3usize, 5, 7] {
        let mut path = vec![leaf];
        while parents[*path.last().unwrap()] != R {
            path.push(parents[*path.last().unwrap()] as usize);
        }
        path.reverse();
        let mut sref = model.new_slot(64).unwrap();
        model
            .prefill(&mut sref, &Input::text(&prompt_a), Logits::None, None)
            .unwrap();
        for &node in &path {
            let rb = read_bytes(&bk, &model.decode(&mut sref, &[tail_a[node]]).unwrap());
            assert_eq!(
                &tree_raw[node * row_b..(node + 1) * row_b],
                rb.as_slice(),
                "Option A tree node {node}"
            );
            let rf = host::decode_f32(Elem::F32, &rb);
            assert_eq!(tam[node], ops::cpu::argmax(&rf, 1, rf.len())[0]);
        }
    }

    // Two slots batched (4 + 4 rows) vs each alone.
    let mut alone = Vec::new();
    for (p, tl) in [(&prompt_a[..], &tail_a[..4]), (&prompt_b[..], &tail_b[..])] {
        let mut s = model.new_slot(64).unwrap();
        model
            .prefill(&mut s, &Input::text(p), Logits::None, None)
            .unwrap();
        let (l, am, tk, k) = model.decode_with_topk(&mut s, tl).unwrap();
        alone.push((read_bytes(&bk, &l), am, tk, k));
    }
    let mut sa = model.new_slot(64).unwrap();
    let mut sb = model.new_slot(64).unwrap();
    model
        .prefill(&mut sa, &Input::text(&prompt_a), Logits::None, None)
        .unwrap();
    model
        .prefill(&mut sb, &Input::text(&prompt_b), Logits::None, None)
        .unwrap();
    let mut items = [
        BatchSlotIn {
            slot: &mut sa,
            ids: &tail_a[..4],
            tree: None,
            taps: None,
        },
        BatchSlotIn {
            slot: &mut sb,
            ids: &tail_b,
            tree: None,
            taps: None,
        },
    ];
    let outs = model.decode_batch_with_topk(&mut items).unwrap();
    for (s, (o, a)) in outs.iter().zip(&alone).enumerate() {
        assert_eq!(
            read_bytes(&bk, &o.0),
            a.0,
            "Option A batched slot {s} logits"
        );
        assert_eq!(
            (&o.1, &o.2, o.3),
            (&a.1, &a.2, a.3),
            "Option A batched slot {s} top-k"
        );
    }
}

#[test]
fn option_a_prefill_chunks_and_2048_invariance() {
    let t = toy_n1(162);
    let (bk, cx) = fresh_cx();
    let m = t.model(cx, ModelOpts::default_for_pack(&t.pack));

    // Short prompt split at 1, 5, 16, 33 vs 40.
    let p40 = ids(3, 40, t.tc.unpadded_vocab);
    let mut a = m.new_slot(64).unwrap();
    let want = prefill_rows(&bk, &m, &mut a, &p40, 40);
    let want_state = a.snapshot(bk.as_ref()).unwrap();
    for chunk in [1usize, 5, 16, 33] {
        let mut s = m.new_slot(64).unwrap();
        let got = prefill_rows(&bk, &m, &mut s, &p40, chunk);
        assert!(got == want, "Option A chunks of {chunk}: logits differ");
        assert!(
            s.snapshot(bk.as_ref()).unwrap() == want_state,
            "Option A chunks of {chunk}: state differs"
        );
    }

    // 2,048 rows vs 4 × 512.
    let p2048 = ids(4, 2048, t.tc.unpadded_vocab);
    let run = |chunk: usize| {
        let mut s = m.new_slot(2048).unwrap();
        let mut last = Vec::new();
        for c in p2048.chunks(chunk) {
            let v = m
                .prefill(&mut s, &Input::text(c), Logits::Last, None)
                .unwrap()
                .unwrap();
            last = read_bytes(&bk, &v);
        }
        (last, s.snapshot(bk.as_ref()).unwrap())
    };
    let (la, sa) = run(2048);
    let (lb, sb) = run(512);
    assert!(la == lb, "Option A 2048 vs 4x512: last-row logits differ");
    let first = sa
        .iter()
        .zip(&sb)
        .find(|(x, y)| x != y)
        .map(|(x, _)| x.0.clone());
    assert_eq!(first, None, "Option A 2048 vs 4x512: state differs");
}
