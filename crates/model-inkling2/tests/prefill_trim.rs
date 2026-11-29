//! Strict 0-ULP GPU tests for T2 (`n1-prefill-trim`):
//! 1. Visit-47 (`L23`) prefill tail trim (`Logits::None` and `Logits::Last`) produces 0-ULP
//!    byte-identical KV stores (all visits), all 4 conv tails on the final visit, final logits
//!    row, and subsequent decode tokens on both the plain fixture and the `hrnax-v3` N1 toy pack.
//! 2. Multi-chunk `2048` vs `256` prefill (`Logits::None` intermediate chunks + `Logits::Last` final
//!    chunk) has `0` diffs across full slot state, final logits, and decode steps.
//! 3. `prefill_with_ring_keep` (`keep = 0`, partial `keep < n`, and `keep = ring.cap()`) preserves
//!    target state, logits, and DFlash2 ring bytes + `(base, len)` bit-for-bit.

#![cfg(target_os = "macos")]

mod modelkit;
mod packkit;

use std::collections::HashMap;
use std::sync::Arc;

use dflash::config::{Pin, admit_config};
use dflash::testkit::tiny::{config_json, random_tensors};
use dflash::{DeviceWeights, GpuDrafter, GpuRing, Kit as DfKit};
use gpu_rt::{Elem, MetalBackend, ScratchPool, metal};
use hrnax_format::{AttnTier, HrnaxPack, V3Layout};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use model_common::Cx;
use model_inkling2::config::Config;
use model_inkling2::store::Tail;
use model_inkling2::taps::target_facts;
use model_inkling2::tentative::{prefill_with_ring, prefill_with_ring_keep};
use model_inkling2::toypack::{toy_hrnax_v3_config_json, toy_n0_layout, write_toy_hrnax_v3_pack};
use model_inkling2::twin::TextConfig;
use model_inkling2::{HrnaxPackSource, Input, Logits, Model, ModelOpts, Slot};
use modelkit::{Kind, cx, decode_rows, first_diff, ids, prefill_rows, read_bytes, snapshot, tiny};
use ops::Ops;
use serde_json::Value;

fn final_tails(slot: &Slot<MetalBackend>) -> [Vec<u8>; 4] {
    let last_v = slot.store.spec().full.len() - 1;
    std::array::from_fn(|ti| read_bytes(slot.store.tail(last_v, Tail::ALL[ti])))
}

fn assert_final_tails_eq(got: &Slot<MetalBackend>, want: &[Vec<u8>; 4], ctx_label: &str) {
    let last_v = got.store.spec().full.len() - 1;
    for (ti, t) in Tail::ALL.iter().enumerate() {
        let g = read_bytes(got.store.tail(last_v, *t));
        assert_eq!(
            g, want[ti],
            "{ctx_label}: final visit {last_v} tail {t:?} byte mismatch"
        );
    }
}

fn n1_layout() -> V3Layout {
    let mut l = toy_n0_layout();
    l.attn_tiers.fill(AttnTier::Bf16);
    l
}

fn fresh_n1_cx() -> Cx<MetalBackend> {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&b), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool).unwrap());
    Cx::new(ops).with_hrnax(hrnax)
}

fn load_toy_n1(seed: u64, opts: ModelOpts) -> (tempfile::TempDir, Model<MetalBackend>) {
    let dir = tempfile::tempdir().unwrap();
    let layout = n1_layout();
    write_toy_hrnax_v3_pack(dir.path(), seed, &layout, &[3]).unwrap();
    let raw = toy_hrnax_v3_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();
    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let model = Model::load(tc, &src, fresh_n1_cx(), opts).unwrap();
    (dir, model)
}

fn tiny_drafter_for(
    m: &Model<MetalBackend>,
    seed: u64,
    sliding_window: usize,
) -> GpuDrafter<MetalBackend> {
    let nv = m.visits.len() as u32;
    let tap_ids = vec![1, 5, 11, nv];
    let mask_id = (m.cfg.unpadded_vocab - 2) as u32;
    let facts = target_facts(&m.cfg, tap_ids, mask_id);
    let pin = Pin {
        name: "tiny-inkling-dflash2",
        num_layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        intermediate: 96,
        sliding_window,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 8,
        selector_top_k: 4,
    };
    let cfg_bytes = serde_json::to_vec(&config_json(&pin, &facts)).unwrap();
    let cfg = admit_config(&cfg_bytes, &pin, &facts).expect("tiny drafter config admits");
    let bits: HashMap<String, Vec<u16>> = random_tensors(&cfg, seed)
        .into_iter()
        .map(|(n, _, b)| (n, b))
        .collect();
    let w = DeviceWeights::from_bits(m.cx.backend().as_ref(), &cfg, |name| bits[name].clone())
        .expect("upload tiny drafter");
    let kit = DfKit::new(Arc::clone(&m.cx.ops));
    GpuDrafter::new(kit, cfg, w)
}

fn ring_snapshot(ring: &GpuRing<MetalBackend>, layers: usize) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for l in 0..layers {
        out.push((format!("l{l}.k"), read_bytes(&ring.k(l))));
        out.push((format!("l{l}.v"), read_bytes(&ring.v(l))));
    }
    out
}

fn verify_trim_0ulp_for_model(m: &Model<MetalBackend>, label: &str) {
    let vocab = m.cfg.unpadded_vocab;
    let dec = ids(901, 6, vocab);

    for n in [5usize, 6, 7, 8, 32] {
        let prompt = ids(700 + n as u64, n, vocab);

        // Untrimmed ground truth: Logits::All (never trims visit 47 or final_norm).
        let mut ref_slot = m.new_slot(128).unwrap();
        let ref_all = prefill_rows(m, &mut ref_slot, &prompt, n);
        let ref_tails = final_tails(&ref_slot);
        let ref_state = snapshot(&ref_slot);
        let ref_dec = decode_rows(m, &mut ref_slot, &dec, 1);

        // Trimmed Logits::Last (single chunk).
        let mut last_slot = m.new_slot(128).unwrap();
        let last_v = m
            .prefill(&mut last_slot, &Input::text(&prompt), Logits::Last, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            &read_bytes(&last_v),
            ref_all.last().unwrap(),
            "{label} n={n}: Logits::Last bytes differ"
        );
        assert_final_tails_eq(&last_slot, &ref_tails, &format!("{label} n={n} Last"));
        assert_eq!(
            first_diff(&snapshot(&last_slot), &ref_state),
            None,
            "{label} n={n}: Logits::Last state diff"
        );
        assert_eq!(
            decode_rows(m, &mut last_slot, &dec, 1),
            ref_dec,
            "{label} n={n}: Logits::Last decode diff"
        );

        // Trimmed Logits::None (single chunk, followed by continuation decode).
        let mut none_slot = m.new_slot(128).unwrap();
        let none_v = m
            .prefill(&mut none_slot, &Input::text(&prompt), Logits::None, None)
            .unwrap();
        assert!(none_v.is_none());
        assert_final_tails_eq(&none_slot, &ref_tails, &format!("{label} n={n} None"));
        assert_eq!(
            first_diff(&snapshot(&none_slot), &ref_state),
            None,
            "{label} n={n}: Logits::None state diff"
        );
        assert_eq!(
            decode_rows(m, &mut none_slot, &dec, 1),
            ref_dec,
            "{label} n={n}: Logits::None decode diff"
        );
    }

    // Multi-chunk continuation (n = 32 split as 16+16 and 21+11, Logits::None then Logits::Last / None).
    let p32 = ids(808, 32, vocab);
    let mut ref_slot = m.new_slot(128).unwrap();
    let ref_all = prefill_rows(m, &mut ref_slot, &p32, 32);
    let ref_tails = final_tails(&ref_slot);
    let ref_state = snapshot(&ref_slot);
    let ref_dec = decode_rows(m, &mut ref_slot, &dec, 1);

    for split in [16usize, 21] {
        let mut s = m.new_slot(128).unwrap();
        assert!(
            m.prefill(&mut s, &Input::text(&p32[..split]), Logits::None, None)
                .unwrap()
                .is_none()
        );
        let last = m
            .prefill(&mut s, &Input::text(&p32[split..]), Logits::Last, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            &read_bytes(&last),
            ref_all.last().unwrap(),
            "{label} split={split}: final logits diff"
        );
        assert_final_tails_eq(&s, &ref_tails, &format!("{label} split={split}"));
        assert_eq!(
            first_diff(&snapshot(&s), &ref_state),
            None,
            "{label} split={split}: state diff"
        );
        assert_eq!(
            decode_rows(m, &mut s, &dec, 1),
            ref_dec,
            "{label} split={split}: decode diff"
        );
    }
}

/// 0-ULP trimmed vs untrimmed prefill on plain fixture (BF16 and F32 KV).
#[test]
fn prefill_trim_zero_ulp_plain() {
    let t = tiny(Kind::Plain);
    for kv in [Elem::BF16, Elem::F32] {
        let m = t.model(cx(), kv);
        verify_trim_0ulp_for_model(&m, &format!("plain/{kv:?}"));
    }
}

/// 0-ULP trimmed vs untrimmed prefill AND `2048` vs `256` chunk check on `hrnax-v3` N1 toy pack
/// (BF16 attention, NVFP4 + MXFP8 MoE, dynamic convs, T8 head).
#[test]
fn prefill_trim_zero_ulp_n1_and_2048_vs_256() {
    let opts = ModelOpts {
        kv: Elem::F32,
        act: Elem::F32,
    };
    let (_dir, m) = load_toy_n1(313, opts);
    verify_trim_0ulp_for_model(&m, "n1-f32");

    // 2048 vs 256 chunk check (Logits::None on earlier chunks, Logits::Last on final chunk).
    let vocab = m.cfg.unpadded_vocab;
    let prompt = ids(5150, 2048, vocab);
    let dec = ids(5151, 4, vocab);

    let mut s_2048 = m.new_slot(2100).unwrap();
    let v_2048 = m
        .prefill(&mut s_2048, &Input::text(&prompt), Logits::Last, None)
        .unwrap()
        .unwrap();
    let b_2048 = read_bytes(&v_2048);
    let tails_2048 = final_tails(&s_2048);
    let snap_2048 = snapshot(&s_2048);
    let dec_2048 = decode_rows(&m, &mut s_2048, &dec, 1);

    let mut s_256 = m.new_slot(2100).unwrap();
    let chunks: Vec<&[u32]> = prompt.chunks(256).collect();
    let mut b_256 = Vec::new();
    for (i, ch) in chunks.iter().enumerate() {
        let want = if i + 1 == chunks.len() {
            Logits::Last
        } else {
            Logits::None
        };
        let out = m.prefill(&mut s_256, &Input::text(ch), want, None).unwrap();
        if i + 1 == chunks.len() {
            b_256 = read_bytes(&out.unwrap());
        } else {
            assert!(out.is_none());
        }
    }
    assert_eq!(b_256, b_2048, "2048 vs 256: final logits diff");
    assert_final_tails_eq(&s_256, &tails_2048, "2048 vs 256");
    assert_eq!(
        first_diff(&snapshot(&s_256), &snap_2048),
        None,
        "2048 vs 256: state diff"
    );
    assert_eq!(
        decode_rows(&m, &mut s_256, &dec, 1),
        dec_2048,
        "2048 vs 256: decode diff"
    );
}

/// Also verify `(BF16, F16)` N1 config (the `--kv-dtype f16` serving path).
#[test]
fn prefill_trim_zero_ulp_n1_f16() {
    let opts = ModelOpts {
        kv: Elem::BF16,
        act: Elem::F16,
    };
    let (_dir, m) = load_toy_n1(419, opts);
    verify_trim_0ulp_for_model(&m, "n1-bf16-f16");
}

/// `prefill_with_ring_keep` skips expired slices (`keep = 0`) and trims partial slices while
/// producing bit-identical DFlash2 ring K/V contents and target state at the final boundary.
#[test]
fn prefill_with_ring_keep_matches_full_ring() {
    let t = tiny(Kind::Plain);
    let m = t.model(cx(), Elem::BF16);
    // sliding_window = 16 -> ring.cap() = 15
    let drafter = tiny_drafter_for(&m, 42, 16);
    let prompt = ids(777, 45, t.cfg.unpadded_vocab);
    let cap = 15usize;

    // Reference: full prefill_with_ring in 9-token chunks.
    let mut ref_slot = m.new_slot(64).unwrap();
    let mut ref_ring = drafter.new_ring().unwrap();
    let mut ref_last = Vec::new();
    for (i, c) in prompt.chunks(9).enumerate() {
        let want = if (i + 1) * 9 >= prompt.len() {
            Logits::Last
        } else {
            Logits::None
        };
        let v = prefill_with_ring(
            &m,
            &mut ref_slot,
            &Input::text(c),
            want,
            &drafter,
            &mut ref_ring,
        )
        .unwrap();
        if let Some(view) = v {
            ref_last = read_bytes(&view);
        }
    }
    let want_state = snapshot(&ref_slot);
    let want_ring = ring_snapshot(&ref_ring, drafter.cfg.num_layers);

    // Trimmed: prompt_end = 45, keep_from = 45 - 15 = 30.
    // Chunks of 9:
    //  0..9   -> keep = 0 (skipped)
    //  9..18  -> keep = 0 (skipped)
    // 18..27  -> keep = 0 (skipped)
    // 27..36  -> keep = 36 - 30 = 6 (partial keep!)
    // 36..45  -> keep = 9 (full)
    let mut got_slot = m.new_slot(64).unwrap();
    let mut got_ring = drafter.new_ring().unwrap();
    let mut got_last = Vec::new();
    let keep_from = prompt.len() - cap;
    let mut pos = 0usize;
    for c in prompt.chunks(9) {
        let end = pos + c.len();
        let want = if end == prompt.len() {
            Logits::Last
        } else {
            Logits::None
        };
        let kf = keep_from.max(pos);
        let max_keep = end.saturating_sub(kf);
        let v = prefill_with_ring_keep(
            &m,
            &mut got_slot,
            &Input::text(c),
            want,
            &drafter,
            &mut got_ring,
            max_keep,
        )
        .unwrap();
        if let Some(view) = v {
            got_last = read_bytes(&view);
        }
        pos = end;
    }

    assert_eq!(got_ring.base(), ref_ring.base());
    assert_eq!(got_ring.len(), ref_ring.len());
    assert_eq!(
        first_diff(
            &ring_snapshot(&got_ring, drafter.cfg.num_layers),
            &want_ring
        ),
        None,
        "drafter ring bytes differ"
    );
    assert_eq!(got_last, ref_last, "final logits differ");
    assert_eq!(
        first_diff(&snapshot(&got_slot), &want_state),
        None,
        "target state differs"
    );
}
