//! Plan N `hrnax-n-dense` (N1): exact BF16 attention in the whole engine, on the toy `hrnax-v3` pack
//! with `attn_tiers` = BF16 on layers 0–2 and T8 on layer 3 (the release's 0–17 / 18–23 split
//! scaled to the toy's 4 layers), native NVFP4 / MXFP8 experts as in `tests/native.rs`; through the
//! real admission, loader and bill — the same conformance as the toy `hrnax-v1` and N0 packs:
//! - exact device byte bill (text and vision weights, bytes and buffer counts);
//! - full forward vs the CPU `f64` twin (BF16 attention weights exact; F16 activations by default,
//!   prefill over two exact bfloat planes), prefill and decode;
//! - strict 0-ULP decode == verify (M=1 vs M=2..16, branching `VerifyTree`, multi-slot batch);
//! - prefill chunks byte-equal however split, and 2,048 rows vs four chunks of 512;
//! - prefill vs decode consistency; BF16 vision + `RowPatch`.

#![cfg(target_os = "macos")]

mod packkit;

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::{AttnTier, HrnaxPack};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts, NativeFmt};
use model_common::{Cx, Uploader};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::config::Config;
use model_inkling2::moe::Experts;
use model_inkling2::toypack::{toy_hrnax_v3_config_json, toy_n0_layout, write_toy_hrnax_v3_pack};
use model_inkling2::tree::VerifyTree;
use model_inkling2::twin::{State as TwinState, TextConfig, Trace as TwinTrace, Twin, Variant};
use model_inkling2::vision::{Rgb, Tiles, VisionScratch, VisionTower, image_tokens, preprocess};
use model_inkling2::{
    BatchSlotIn, HrnaxPackSource, Input, Logits, Model, ModelOpts, RowPatch, Slot,
};
use ops::Ops;
use serde_json::Value;

type B = MetalBackend;

/// Per layer: format and whether a row spans more than 15 E8M0 steps.
const LAYERS: [(NativeFmt, bool); 4] = [
    (NativeFmt::NvFp4, false),
    (NativeFmt::NvFp4, false),
    (NativeFmt::MxFp8, false),
    (NativeFmt::MxFp8, true),
];
const WIDE: [u32; 1] = [3];

/// Layers whose attention is exact BF16 in the toy N1 layout.
const BF16_ATTN: [bool; 4] = [true, true, true, false];

fn n1_layout() -> hrnax_format::V3Layout {
    let mut l = toy_n0_layout();
    for (i, &b) in BF16_ATTN.iter().enumerate() {
        if b {
            l.attn_tiers[i] = AttnTier::Bf16;
        }
    }
    l
}

struct Toy {
    _dir: tempfile::TempDir,
    pack: HrnaxPack,
    cfg: Config,
    tc: TextConfig,
}

fn toy(seed: u64) -> Toy {
    let dir = tempfile::tempdir().unwrap();
    let layout = n1_layout();
    write_toy_hrnax_v3_pack(dir.path(), seed, &layout, &WIDE).unwrap();
    let raw = toy_hrnax_v3_config_json(&layout);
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

    fn model(&self, cx: Cx<B>, kv: Elem) -> Model<B> {
        Model::load(
            self.tc.clone(),
            &self.src(),
            cx,
            ModelOpts {
                kv,
                ..ModelOpts::default()
            },
        )
        .unwrap()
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

/// Same argmax, or a near tie: the reference's margin between its pick and the other pick is
/// within 4× the row's RMS logit difference (the toy's random 200k-wide logits are flat, so a
/// 1e-3 relative error can swap two picks that are a hair apart).
fn argmax_same_or_tie(what: &str, got: &[f32], want: &[f32]) {
    let (ag, aw) = (
        ops::cpu::argmax(got, 1, got.len())[0] as usize,
        ops::cpu::argmax(want, 1, want.len())[0] as usize,
    );
    if ag == aw {
        return;
    }
    let err = (got
        .iter()
        .zip(want)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum::<f64>()
        / got.len() as f64)
        .sqrt();
    let margin = f64::from(want[aw]) - f64::from(want[ag]);
    eprintln!("{what}: argmax {ag} vs {aw}, reference margin {margin:.3e}, row rms diff {err:.3e}");
    assert!(
        margin <= 4.0 * err,
        "{what}: argmax {ag} vs {aw} with margin {margin:.3e} > 4 x {err:.3e} is not a tie"
    );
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

// ------------------------------------------------------------------ tests

#[test]
fn n1_toy_pack_admits_loads_and_bills_exact() {
    let t = toy(5);
    let q = t.pack.config().unwrap();
    assert!(q.is_v3());
    assert_eq!(t.pack.admission().dense_bf16.len(), 6 * 3);
    let nb = &t.pack.admission().native_banks;
    assert_eq!(nb.len(), 4);
    assert!(t.pack.admission().expert_banks.is_empty());
    for (l, &(_, wide)) in LAYERS.iter().enumerate() {
        let b = t
            .pack
            .native_bank(&format!("model.llm.layers.{l}.mlp.experts"))
            .unwrap();
        assert!(b.values_checked);
        let w = u64::from(wide);
        assert_eq!(
            (b.w13_wide_rows.count(), b.w2_wide_rows.count()),
            (w, w),
            "layer {l}"
        );
    }

    let params = BillParams {
        ctx: 512,
        slots: 2,
        kv_bits: 16,
        act_f32: false,
        vision: true,
        drafter: None,
        prefill_chunk: 2048,
    };
    let bl = bill::bill_hrnax(&t.cfg, &t.tc, &t.pack, &params).unwrap();
    assert!(bill::largest_buffer_hrnax(&t.pack) > 0);
    let (bk, cx) = fresh_cx();
    let before = bk.memory();
    let m = t.model(cx, Elem::BF16);
    let after = bk.memory();
    let wt = bl.term("weights.text").unwrap();
    assert_eq!(
        after.weights_bytes - before.weights_bytes,
        wt.exact,
        "text weight bytes"
    );
    assert_eq!(
        after.buffers - before.buffers,
        wt.buffers,
        "text weight buffers"
    );

    for (l, &(fmt, wide)) in LAYERS.iter().enumerate() {
        let Experts::Native(bank) = &m.layers[l].moe.experts else {
            panic!("layer {l}: experts are not native");
        };
        assert_eq!(bank.fmt(), fmt, "layer {l}");
        let want = if wide { Elem::BF16 } else { Elem::F16 };
        assert_eq!(
            (bank.gate_up_tile, bank.down_tile),
            (want, want),
            "layer {l}"
        );
        assert_eq!(bank.gate_up.g.is_some(), fmt == NativeFmt::NvFp4);
        assert_eq!(bank.gate_up.rexp.is_some(), fmt == NativeFmt::MxFp8);
        let layer = &m.layers[l];
        for (name, lin) in [
            ("q", &layer.q),
            ("k", &layer.k),
            ("v", &layer.v),
            ("r", &layer.r),
            ("o", &layer.o),
            ("gate", &layer.gate),
        ] {
            if BF16_ATTN[l] {
                assert!(lin.is_bf16(), "layer {l} {name}: exact BF16 attention");
            } else {
                assert!(lin.is_hrnax(), "layer {l} {name}: T8 attention");
            }
        }
        assert_eq!(
            t.pack.config().unwrap().attn_tier(l as u32),
            Some(if BF16_ATTN[l] {
                AttnTier::Bf16
            } else {
                AttnTier::T8
            })
        );
    }
    assert!(m.head.is_hrnax());

    let src = t.src();
    let up = Uploader::new(Arc::clone(&bk));
    let before = bk.memory();
    let _vision = VisionTower::load(&t.cfg.vision, &src, &up, &bk).unwrap();
    let after = bk.memory();
    let wv = bl.term("weights.vision").unwrap();
    assert_eq!(
        after.weights_bytes - before.weights_bytes,
        wv.exact,
        "vision bytes"
    );
    assert_eq!(after.buffers - before.buffers, wv.buffers, "vision buffers");
    m.warm_decode_rows_pipelines().unwrap();
}

#[test]
fn n1_toy_matches_f64_twin_prefill_and_decode() {
    let t = toy(77);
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

    let (bk, cx) = fresh_cx();
    let m = t.model(cx.clone(), Elem::F32);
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
    let (rp, rd) = (rel_rms(&got_p, &twin_flat), rel_rms(&got_d, &twin_flat));
    eprintln!(
        "N1 toy vs f64 twin: prefill logits {rp:.3e}, decode logits {rd:.3e}, worst visit {:.3e} at {}",
        worst.0, worst.1
    );
    assert!(rp < 5e-3, "prefill logits rel {rp:.3e}");
    assert!(rd < 5e-3, "decode logits rel {rd:.3e}");
    assert!(worst.0 < 5e-3, "{} rel {:.3e}", worst.1, worst.0);
    let vl = t.tc.unpadded_vocab;
    for r in 0..seq.len() {
        let row = |v: &[f32]| v[r * vl..(r + 1) * vl].to_vec();
        argmax_same_or_tie(&format!("row {r} prefill"), &row(&got_p), &row(&twin_flat));
        argmax_same_or_tie(&format!("row {r} decode"), &row(&got_d), &row(&twin_flat));
    }
}

#[test]
fn n1_toy_decode_verify_strict_0_ulp_single_tree_and_multi_slot() {
    let t = toy(53);
    let (bk, cx) = fresh_cx();
    let model = t.model(cx, Elem::BF16);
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
        assert_eq!(got, want_rows, "M={step_m}: logits not 0-ULP equal to M=1");
        assert_eq!(
            sm.snapshot(bk.as_ref()).unwrap(),
            want_snap,
            "M={step_m}: state not 0-ULP equal to M=1"
        );
    }

    // Branching tree: every node equal to the M=1 decode of its path.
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
                "tree node {node}"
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
        assert_eq!(read_bytes(&bk, &o.0), a.0, "batched slot {s} logits");
        assert_eq!(
            (&o.1, &o.2, o.3),
            (&a.1, &a.2, a.3),
            "batched slot {s} top-k"
        );
    }
}

#[test]
fn n1_toy_prefill_chunks_byte_equal_however_split() {
    let t = toy(61);
    let (bk, cx) = fresh_cx();
    let m = t.model(cx, Elem::BF16);
    let p = ids(3, 40, t.tc.unpadded_vocab);
    let mut a = m.new_slot(64).unwrap();
    let want = prefill_rows(&bk, &m, &mut a, &p, 40);
    let want_state = a.snapshot(bk.as_ref()).unwrap();
    for chunk in [1usize, 5, 16, 33] {
        let mut s = m.new_slot(64).unwrap();
        let got = prefill_rows(&bk, &m, &mut s, &p, chunk);
        assert!(got == want, "chunks of {chunk}: logits bytes differ");
        assert!(
            s.snapshot(bk.as_ref()).unwrap() == want_state,
            "chunks of {chunk}: state differs"
        );
    }
}

#[test]
fn n1_toy_prefill_2048_rows_equals_four_chunks_of_512() {
    let t = toy(62);
    let (bk, cx) = fresh_cx();
    let m = t.model(cx, Elem::BF16);
    let p = ids(4, 2048, t.tc.unpadded_vocab);
    let run = |chunk: usize| {
        let mut s = m.new_slot(2048).unwrap();
        let mut last = Vec::new();
        for c in p.chunks(chunk) {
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
    assert!(la == lb, "2,048 vs 4 x 512: last-row logits differ");
    let first = sa
        .iter()
        .zip(&sb)
        .find(|(x, y)| x != y)
        .map(|(x, _)| x.0.clone());
    assert_eq!(first, None, "2,048 vs 4 x 512: state");
}

#[test]
fn n1_toy_prefill_vs_decode_consistency() {
    let t = toy(71);
    let (bk, cx) = fresh_cx();
    let m = t.model(cx, Elem::BF16);
    let seq = [200_000u32, 12, 34, 56, 78, 90, 111, 222, 333, 444];
    let mut sp = m.new_slot(64).unwrap();
    let lp = read_f32(
        &bk,
        &m.prefill(&mut sp, &Input::text(&seq), Logits::All, None)
            .unwrap()
            .unwrap(),
    );
    let mut sd = m.new_slot(64).unwrap();
    let mut ld = Vec::new();
    for &tok in &seq {
        ld.extend(read_f32(&bk, &m.decode(&mut sd, &[tok]).unwrap()));
    }
    let r = rel_rms(&ld, &lp);
    eprintln!("N1 toy prefill vs decode: rel_rms {r:.3e}");
    assert!(r < 1e-2, "prefill vs decode rel {r:.3e}");
    let vl = t.tc.unpadded_vocab;
    for r in 0..seq.len() {
        let row = |v: &[f32]| v[r * vl..(r + 1) * vl].to_vec();
        argmax_same_or_tie(&format!("row {r} decode vs prefill"), &row(&ld), &row(&lp));
    }

    // BF16 vision tower + RowPatch into the native-expert text model.
    let src = t.src();
    let up = Uploader::new(Arc::clone(&bk));
    let vision = VisionTower::load(&t.cfg.vision, &src, &up, &bk).unwrap();
    let side = 40u32;
    let rgb = Rgb {
        height: side,
        width: side,
        data: (0..(side * side * 3) as usize)
            .map(|i| ((i * 29 + 17) & 0xFF) as u8)
            .collect(),
    };
    let px = preprocess(&rgb);
    let n_img = image_tokens(side, side);
    let ws = VisionScratch::new(&bk, &vision.cfg, n_img, Tiles::default()).unwrap();
    let elems = u64::from(n_img) * u64::from(vision.cfg.text_hidden_size);
    let img = View::new(
        bk.alloc(elems * 4, BufKind::Scratch).unwrap(),
        Elem::F32,
        elems,
    );
    vision.encode(&m.cx, &ws, &px, &img, None).unwrap();
    let mut prompt = vec![200_000u32];
    prompt.extend(std::iter::repeat_n(200_054u32, n_img as usize));
    prompt.push(7);
    let patches = [RowPatch { at: 1, rows: &img }];
    let mut s1 = m.new_slot(64).unwrap();
    let lpat = read_f32(
        &bk,
        &m.prefill(
            &mut s1,
            &Input {
                ids: &prompt,
                patches: &patches,
            },
            Logits::Last,
            None,
        )
        .unwrap()
        .unwrap(),
    );
    assert!(lpat.iter().all(|x| x.is_finite()));
    let mut s2 = m.new_slot(64).unwrap();
    let lplain = read_f32(
        &bk,
        &m.prefill(&mut s2, &Input::text(&prompt), Logits::Last, None)
            .unwrap()
            .unwrap(),
    );
    assert_ne!(lpat, lplain, "RowPatch had no effect");
}
