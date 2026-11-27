//! GPU tests for `taps.rs` and `tentative.rs`:
//! - `taps_change_no_byte`: turning taps on during prefill and decode (BF16 & U8 KV)
//!   changes no byte of target logits or slot state.
//! - `pack_taps_matches_host_bf16`: GPU tap repacking matches host BF16 conversion bit-for-bit.
//! - `tentative_commit_a_of_m_equals_plain_bytes`: for every `m in 1..=8` and `a in 0..=m`,
//!   `VerifyStep::begin` + `commit_with_ring(a)` leaves identical target state bytes, identical
//!   next-token logits bytes, and identical drafter `GpuRing` bytes as `a` plain single-token steps.
//! - `inkling_draft_target_gpu_matches_cpu_and_runs_tiny_drafter`: `InklingDraftTarget` matches
//!   `embed`/`head_logits` and runs a full `GpuDrafter::draft` round.

#![cfg(target_os = "macos")]

mod modelkit;

use std::collections::HashMap;
use std::sync::Arc;

use dflash::config::{Pin, admit_config};
use dflash::testkit::tiny::{config_json, random_tensors};
use dflash::{DeviceWeights, DraftTarget, DraftTargetGpu, GpuDrafter, GpuRing, Kit as DfKit};
use gpu_rt::{Backend, BufKind, Elem, View};
use model_inkling2::taps::{
    InklingDraftTarget, TapBufs, inkling2_target_facts, pack_taps, target_facts,
};
use model_inkling2::tentative::{VerifyStep, prefill_with_ring};
use model_inkling2::{Input, Logits, Model, Taps};
use modelkit::*;

fn tiny_drafter_for(m: &Model<B>, seed: u64, sliding_window: usize) -> GpuDrafter<B> {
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

fn ring_snapshot(ring: &GpuRing<B>, layers: usize) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for l in 0..layers {
        out.push((format!("l{l}.k"), read_bytes(&ring.k(l))));
        out.push((format!("l{l}.v"), read_bytes(&ring.v(l))));
    }
    out
}

/// Turning taps on changes NO byte of target logits or slot state, in both prefill and decode,
/// at BF16 and 8-bit KV.
#[test]
fn taps_change_no_byte() {
    let kind = Kind::Plain;
    {
        let t = tiny(kind);
        for kv in [Elem::BF16, Elem::U8] {
            let m = t.model(cx(), kv);
            let prompt = ids(101, 13, t.cfg.unpadded_vocab);
            let dec = ids(102, 5, t.cfg.unpadded_vocab);
            let nv = m.visits.len() as u32;
            let tap_ids = [1u32, 5, 11, nv];

            // Without taps.
            let mut s_off = m.new_slot(64).unwrap();
            let lp_off = read_bytes(
                &m.prefill(&mut s_off, &Input::text(&prompt), Logits::All, None)
                    .unwrap()
                    .unwrap(),
            );
            let ld_off = read_bytes(&m.step(&mut s_off, &Input::text(&dec), None).unwrap());
            m.commit(&mut s_off, dec.len() as u32).unwrap();
            let st_off = snapshot(&s_off);

            // With taps on prefill AND decode.
            let mut s_on = m.new_slot(64).unwrap();
            let b = backend();
            let pre_len = (tap_ids.len() * prompt.len() * t.cfg.hidden) as u64;
            let pre_out = View::new(
                b.alloc(pre_len * 4, BufKind::Scratch).unwrap(),
                Elem::F32,
                pre_len,
            );
            let lp_on = read_bytes(
                &m.prefill(
                    &mut s_on,
                    &Input::text(&prompt),
                    Logits::All,
                    Some(&Taps::new(&tap_ids, &pre_out)),
                )
                .unwrap()
                .unwrap(),
            );

            let tap_bufs =
                TapBufs::alloc(b.as_ref(), tap_ids.len() as u32, t.cfg.hidden as u32).unwrap();
            let step =
                VerifyStep::begin(&m, &mut s_on, &dec, Some(&tap_ids), Some(&tap_bufs)).unwrap();
            let ld_on = read_bytes(step.logits());
            step.commit(&m, &mut s_on, dec.len() as u32).unwrap();
            let st_on = snapshot(&s_on);

            assert_eq!(
                lp_on, lp_off,
                "{kind:?}/{kv:?}: prefill logits changed with taps"
            );
            assert_eq!(
                ld_on, ld_off,
                "{kind:?}/{kv:?}: decode logits changed with taps"
            );
            assert_eq!(
                first_diff(&st_on, &st_off),
                None,
                "{kind:?}/{kv:?}: state changed with taps"
            );
        }
    }
}

/// GPU `pack_taps` converts tap-major F32 `[num_taps][total_rows][hidden]` into row-major BF16
/// `[keep_rows][num_taps * hidden]` bit-identically to host BF16 rounding.
#[test]
fn pack_taps_matches_host_bf16() {
    let t = tiny(Kind::Plain);
    let m = t.model(cx(), Elem::BF16);
    let num_taps = 4u32;
    let total_rows = 7u32;
    let row_start = 2u32;
    let keep_rows = 4u32;
    let hidden = 32u32;

    let src_vals: Vec<f32> = (0..(num_taps * total_rows * hidden))
        .map(|i| ((i as i32 * 37 % 200) - 100) as f32 * 0.03125 + 0.001)
        .collect();
    let b = backend();
    let src_bytes = gpu_rt::elem::host::encode_f32(Elem::F32, &src_vals);
    let src_buf = b.alloc(src_bytes.len() as u64, BufKind::Scratch).unwrap();
    b.write(&src_buf, 0, &src_bytes).unwrap();
    let src = View::new(src_buf, Elem::F32, src_vals.len() as u64);

    let dst_len = u64::from(keep_rows) * u64::from(num_taps) * u64::from(hidden);
    let dst = View::new(
        b.alloc(dst_len * 2, BufKind::Scratch).unwrap(),
        Elem::BF16,
        dst_len,
    );

    let mut batch = b.begin();
    pack_taps(
        &m.kit, &mut batch, &src, num_taps, total_rows, row_start, keep_rows, hidden, &dst,
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();

    let got_bytes = read_bytes(&dst);
    let mut want_u16 = Vec::with_capacity(dst_len as usize);
    for r in 0..keep_rows {
        for tap in 0..num_taps {
            for h in 0..hidden {
                let idx = ((tap * total_rows + (row_start + r)) * hidden + h) as usize;
                want_u16.push(ops::cpu::bf16_bits_from_f64(f64::from(src_vals[idx])));
            }
        }
    }
    let want_bytes = gpu_rt::elem::host::u16_bytes(&want_u16);
    assert_eq!(got_bytes, want_bytes);
}

/// Commit of `a` of `m` tentative rows equals `a` plain decode steps in bytes
/// for every `m` in `1..=8` and every `a` in `0..=m` — target state, next logits, AND drafter ring!
#[test]
fn tentative_commit_a_of_m_equals_plain_bytes() {
    let kind = Kind::Plain;
    {
        let t = tiny(kind);
        let m = t.model(cx(), Elem::BF16);
        let drafter = tiny_drafter_for(&m, 42, 16);
        let tap_bufs = TapBufs::alloc(
            m.cx.backend().as_ref(),
            drafter.cfg.tap_ids.len() as u32,
            t.cfg.hidden as u32,
        )
        .unwrap();
        let prompt = ids(201, 9, t.cfg.unpadded_vocab);
        let draft_all = ids(202, 8, t.cfg.unpadded_vocab);
        let next = ids(203, 1, t.cfg.unpadded_vocab);

        for m_rows in 1..=8usize {
            let batch_ids = &draft_all[..m_rows];
            for a in 0..=m_rows {
                // Plain reference: prefill + `a` single-token steps with ring updates.
                let mut plain_slot = m.new_slot(64).unwrap();
                let mut plain_ring = drafter.new_ring().unwrap();
                prefill_with_ring(
                    &m,
                    &mut plain_slot,
                    &Input::text(&prompt),
                    Logits::None,
                    &drafter,
                    &mut plain_ring,
                )
                .unwrap();
                let mut want_rows = Vec::new();
                for &tok in &batch_ids[..a] {
                    let st = VerifyStep::begin(
                        &m,
                        &mut plain_slot,
                        &[tok],
                        Some(&drafter.cfg.tap_ids),
                        Some(&tap_bufs),
                    )
                    .unwrap();
                    want_rows.push(read_bytes(&st.row(0)));
                    st.commit_with_ring(
                        &m,
                        &mut plain_slot,
                        1,
                        &drafter,
                        &mut plain_ring,
                        &tap_bufs,
                    )
                    .unwrap();
                }
                let want_state = snapshot(&plain_slot);
                let want_ring = ring_snapshot(&plain_ring, drafter.cfg.num_layers);
                want_rows.extend(decode_rows(&m, &mut plain_slot, &next, 1));

                // Tentative batch of `m_rows`, then commit `a`.
                let mut s = m.new_slot(64).unwrap();
                let mut ring = drafter.new_ring().unwrap();
                prefill_with_ring(
                    &m,
                    &mut s,
                    &Input::text(&prompt),
                    Logits::None,
                    &drafter,
                    &mut ring,
                )
                .unwrap();
                let st = VerifyStep::begin(
                    &m,
                    &mut s,
                    batch_ids,
                    Some(&drafter.cfg.tap_ids),
                    Some(&tap_bufs),
                )
                .unwrap();
                let mut got_rows = Vec::new();
                for idx in 0..a {
                    got_rows.push(read_bytes(&st.row(idx as u32)));
                }
                st.commit_with_ring(&m, &mut s, a as u32, &drafter, &mut ring, &tap_bufs)
                    .unwrap();
                assert_eq!(s.len() as usize, prompt.len() + a);
                assert_eq!(ring.end() as usize, prompt.len() + a);
                assert_eq!(
                    first_diff(&snapshot(&s), &want_state),
                    None,
                    "{kind:?} m={m_rows} a={a}: target state"
                );
                assert_eq!(
                    first_diff(&ring_snapshot(&ring, drafter.cfg.num_layers), &want_ring),
                    None,
                    "{kind:?} m={m_rows} a={a}: drafter ring"
                );
                got_rows.extend(decode_rows(&m, &mut s, &next, 1));
                assert_eq!(
                    got_rows, want_rows,
                    "{kind:?} m={m_rows} a={a}: logits bytes"
                );
            }
        }
    }
}

/// `InklingDraftTarget` implements `DraftTargetGpu` matching `DraftTarget`
/// (including padded `head_out > unpadded_vocab`), and drives a full `GpuDrafter::draft`.
#[test]
fn inkling_draft_target_gpu_matches_cpu_and_runs_tiny_drafter() {
    // Also verify real Inkling 2 Mini facts match dflash's pinned reference facts.
    let mini_cfg = model_inkling2::twin::TextConfig {
        hidden: 2304,
        layers: 24,
        core_start: 6,
        core_end: 18,
        passes: 3,
        gate_rank: 64,
        heads: 24,
        kv_heads: 8,
        head_dim: 128,
        swa_heads: 24,
        swa_kv_heads: 8,
        swa_head_dim: 128,
        d_rel: 16,
        rel_extent: 1024,
        window: 1024,
        local_layers: (0..24).filter(|l| l % 6 != 5).collect(),
        conv_k: 4,
        block: 6,
        experts: 128,
        topk: 8,
        inter: 1152,
        gate_cap: 4.0,
        up_cap: 25.0,
        logit_cap: 30.0,
        route_scale: 8.0,
        qk_clip: 22.627,
        rel_clip: 8.0,
        n_floor: 8192.0,
        alpha: 0.1,
        eps: 1e-6,
        vocab: 201_024,
        unpadded_vocab: 200_058,
    };
    assert_eq!(
        inkling2_target_facts(&mini_cfg),
        dflash::testkit::tiny::inkling2_mini_facts()
    );

    let kind = Kind::Plain;
    {
        let t = tiny(kind);
        let m = t.model(cx(), Elem::BF16);
        let drafter = tiny_drafter_for(&m, 99, 2048);
        let target = InklingDraftTarget::from_drafter_cfg(&m, &drafter.cfg);

        // Verify embed_gpu matches embed bytes.
        let sample_ids = [1u32, 7, drafter.cfg.mask_id, 13];
        let emb_cpu = target.embed(&sample_ids);
        let b = backend();
        let emb_view = View::new(
            b.alloc(
                (sample_ids.len() * t.cfg.hidden * 2) as u64,
                BufKind::Scratch,
            )
            .unwrap(),
            Elem::BF16,
            (sample_ids.len() * t.cfg.hidden) as u64,
        );
        let mut batch = b.begin();
        target
            .embed_gpu(&m.cx.ops, &mut batch, &sample_ids, &emb_view)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        assert_eq!(read_f32(&emb_view), emb_cpu, "{kind:?}: embed_gpu == embed");

        // Verify head_gpu matches head_logits (uncapped, sliced to unpadded_vocab).
        let head_cpu = target.head_logits(&emb_cpu, sample_ids.len());
        let logits_view = View::new(
            b.alloc(
                (sample_ids.len() * t.cfg.unpadded_vocab * 4) as u64,
                BufKind::Scratch,
            )
            .unwrap(),
            Elem::F32,
            (sample_ids.len() * t.cfg.unpadded_vocab) as u64,
        );
        let mut batch = b.begin();
        target
            .head_gpu(
                &m.cx.ops,
                &mut batch,
                &emb_view,
                sample_ids.len() as u32,
                &logits_view,
            )
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        assert_eq!(
            read_f32(&logits_view),
            head_cpu,
            "{kind:?}: head_gpu == head_logits"
        );

        // End-to-end: prefill with ring + draft a chain of 7 tokens.
        let prompt = ids(303, 12, t.cfg.unpadded_vocab);
        let mut slot = m.new_slot(64).unwrap();
        let mut ring = drafter.new_ring().unwrap();
        prefill_with_ring(
            &m,
            &mut slot,
            &Input::text(&prompt),
            Logits::Last,
            &drafter,
            &mut ring,
        )
        .unwrap();
        assert_eq!(ring.end(), prompt.len() as u64);
        let draft = drafter
            .draft(&target, &ring, 5, prompt.len() as u64, 7)
            .unwrap();
        assert_eq!(draft.chain.tokens.len(), 7);
        assert!(
            draft
                .chain
                .tokens
                .iter()
                .all(|&tok| (tok as usize) < t.cfg.unpadded_vocab),
            "all drafted tokens must be in 0..valid_vocab"
        );
    }
}
