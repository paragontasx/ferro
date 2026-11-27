//! The CPU twin on the tiny drafter: shapes, the ring window and its edges, the mask token, the soft cap after the
//! correction, the chain as the selector's best path, and the proposers.

use dflash::testkit::tiny::{TINY_MASK, inkling_like_facts, raw_uncapped_facts, tiny_twin};
use dflash::testkit::{ScriptedDrafter, TinyTarget};
use dflash::twin::forward::{block, context_entry, encode, visible_from};
use dflash::twin::math::{conv2tap, linear, softcap};
use dflash::twin::ring::Ring;
use dflash::twin::select::{chain, edge, follow, lattice, readout, score};
use dflash::twin::{Draft, TwinDrafter};
use dflash::{DraftTarget, Proposer, Softcap, SoftcapMode};

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A twin with `n` committed tokens at positions `0..n`.
fn primed(seed: u64, n: u64) -> (TwinDrafter, TinyTarget) {
    let (mut d, t) = tiny_twin(inkling_like_facts(), seed);
    for p in 0..n {
        d.commit_taps(p, &t.taps(p));
    }
    (d, t)
}

#[test]
fn shapes() {
    let (d, t) = primed(1, 12);
    let cfg = &d.cfg;
    let Draft {
        hidden,
        readout,
        chain,
    } = d.draft(&t, 42, 12, 7);
    assert_eq!(hidden.len(), cfg.block_size * cfg.hidden);
    assert_eq!((readout.m, readout.k), (7, 4));
    assert_eq!(readout.cand.len(), 7 * 4);
    assert_eq!(readout.unary.len(), 7 * 4);
    assert_eq!(readout.hp.len(), 7 * cfg.selector_rank);
    assert_eq!(chain.tokens.len(), 7);
    assert_eq!(chain.scores.len(), 7 * 4);
    for s in 0..7 {
        let row = &readout.cand[s * 4..(s + 1) * 4];
        assert!(
            row.iter().all(|&c| (c as usize) < t.facts().valid_vocab),
            "candidates below valid_vocab"
        );
        assert!(
            row.contains(&chain.tokens[s]),
            "slot {s}: token among its candidates"
        );
        // Sorted by logit descending.
        let u = &readout.unary[s * 4..(s + 1) * 4];
        assert!(u.windows(2).all(|w| w[0] >= w[1]), "slot {s}: {u:?}");
    }
    let ring = &d.ring;
    assert_eq!((ring.base(), ring.len(), ring.end()), (0, 12, 12));
    assert_eq!(ring.get(0).len(), cfg.num_layers);
    assert_eq!(ring.get(0)[0].0.len(), cfg.kv_width());
}

#[test]
fn deterministic_and_seed_dependent() {
    let (a, t) = primed(3, 9);
    let (b, _) = primed(3, 9);
    let (c, tc) = primed(4, 9);
    let (da, db, dc) = (
        a.draft(&t, 7, 9, 7),
        b.draft(&t, 7, 9, 7),
        c.draft(&tc, 7, 9, 7),
    );
    assert_eq!(bits(&da.hidden), bits(&db.hidden));
    assert_eq!(da.chain, db.chain);
    assert_ne!(bits(&da.hidden), bits(&dc.hidden));
}

#[test]
fn ring_keeps_the_window_minus_one() {
    let (d, _) = primed(5, 2100);
    // window 2048 → 2047 positions, ending at the slot's position.
    assert_eq!(d.cfg.ring_rows(), 2047);
    assert_eq!(
        (d.ring.len(), d.ring.base(), d.ring.end()),
        (2047, 2100 - 2047, 2100)
    );
}

#[test]
fn ring_window_edges() {
    // Row t of a block at P sees ring positions ≥ P + t − 2047: row 0 all 2,047, row 7 the newest 2,040.
    let p = 5000u64;
    let base = p - 2047;
    for t in 0..8u64 {
        let first = visible_from(base, 2047, p + t, 2048);
        assert_eq!(first, t as usize, "row {t}");
        assert_eq!(2047 - first, 2047 - t as usize);
    }
    // A ring holding older positions than the window: they are hidden, not read.
    assert_eq!(visible_from(p - 3000, 3000, p, 2048), 3000 - 2047);
    // A short ring (a fresh request): everything visible.
    assert_eq!(visible_from(p - 10, 10, p + 7, 2048), 0);
}

#[test]
fn cropping_to_2047_loses_nothing() {
    // Positions 0..=2047 committed: the crop drops position 0. A ring that never saw position 0 and a ring that kept
    // it (capacity 4096) give the same block, to the bit: the window hides position 0 from every row.
    let (full, t) = primed(6, 2048);
    let (mut skipped, _) = tiny_twin(inkling_like_facts(), 6);
    for p in 1..2048 {
        skipped.commit_taps(p, &t.taps(p));
    }
    let mut kept = skipped.clone();
    kept.ring = Ring::new(4096);
    for p in 0..2048 {
        kept.commit_taps(p, &t.taps(p));
    }
    assert_eq!((full.ring.base(), full.ring.len()), (1, 2047));
    assert_eq!((kept.ring.base(), kept.ring.len()), (0, 2048));
    let a = full.draft(&t, 9, 2048, 7);
    let b = skipped.draft(&t, 9, 2048, 7);
    let c = kept.draft(&t, 9, 2048, 7);
    assert_eq!(bits(&a.hidden), bits(&b.hidden));
    assert_eq!(bits(&a.hidden), bits(&c.hidden));

    // The oldest visible position (2048 − 2047 = 1) does reach the block.
    let mut changed = skipped.clone();
    changed.ring.clear();
    changed.commit_taps(1, &t.taps(99_999));
    for p in 2..2048 {
        changed.commit_taps(p, &t.taps(p));
    }
    assert_ne!(bits(&changed.draft(&t, 9, 2048, 7).hidden), bits(&a.hidden));
}

#[test]
fn a_gap_starts_a_new_run_and_a_stale_ring_is_not_read() {
    let (mut d, t) = primed(7, 20);
    d.commit_taps(25, &t.taps(25));
    assert_eq!((d.ring.base(), d.ring.len(), d.ring.end()), (25, 1, 26));
    // A round at a position the ring does not end at drafts blind: equal to an empty ring.
    let (blind, _) = primed(7, 0);
    assert_eq!(
        bits(&d.draft(&t, 3, 40, 7).hidden),
        bits(&blind.draft(&t, 3, 40, 7).hidden)
    );
}

#[test]
fn context_entry_ropes_k_only() {
    let (d, t) = tiny_twin(inkling_like_facts(), 8);
    let cfg = &d.cfg;
    let enc = encode(cfg, &d.w, &t.taps(1));
    let at0 = context_entry(cfg, &d.w, &enc, 0);
    let at9 = context_entry(cfg, &d.w, &enc, 9);
    for l in 0..cfg.num_layers {
        let v = linear(&d.w.layers[l].v, cfg.kv_width(), cfg.hidden, &enc, 1);
        assert_eq!(
            bits(&at0[l].1),
            bits(&v),
            "V is v_proj(enc), no norm, no RoPE"
        );
        assert_eq!(
            bits(&at9[l].1),
            bits(&v),
            "V does not depend on the position"
        );
        assert_ne!(bits(&at0[l].0), bits(&at9[l].0), "K is rotated by position");
        let k = linear(&d.w.layers[l].k, cfg.kv_width(), cfg.hidden, &enc, 1);
        let kn = ops::cpu::rms_norm(
            &k,
            cfg.kv_heads,
            cfg.head_dim,
            Some(&d.w.layers[l].k_norm),
            1e-6,
            gpu_rt::Elem::BF16,
        );
        assert_eq!(
            bits(&at0[l].0),
            bits(&kn),
            "RoPE at position 0 is the identity"
        );
    }
}

#[test]
fn conv_shift_stays_inside_the_block() {
    // Identity base (tap 0 = 1, tap 1 = 0) and zero deltas: the conv is the identity.
    let (h, g, rows) = (32usize, 16usize, 3usize);
    let x: Vec<f32> = (0..rows * h).map(|i| (i as f32) * 0.25 - 3.0).collect();
    let mut base = vec![0f32; 2 * 2 * h];
    base[..h].fill(1.0);
    base[2 * h..3 * h].fill(1.0);
    let delta = vec![0f32; rows * 2 * 2 * (h / g)];
    assert_eq!(bits(&conv2tap(&x, rows, h, g, &delta, &base, 0)), bits(&x));
    // Tap 1 only: row 0 reads zero, row t reads row t − 1.
    let mut shift = vec![0f32; 2 * 2 * h];
    shift[h..2 * h].fill(1.0);
    let y = conv2tap(&x, rows, h, g, &delta, &shift, 0);
    assert!(y[..h].iter().all(|&v| v == 0.0));
    assert_eq!(bits(&y[h..]), bits(&x[..(rows - 1) * h]));
    // A group's delta moves only that group's 16 channels.
    let mut d1 = delta.clone();
    d1[1] = 0.5; // row 0, side 0, tap 0, group 1
    let z = conv2tap(&x, rows, h, g, &d1, &base, 0);
    for ch in 0..h {
        let same = z[ch].to_bits() == x[ch].to_bits();
        assert_eq!(same, ch / g != 1 || x[ch] == 0.0, "channel {ch}");
    }
}

#[test]
fn the_block_is_root_then_masks() {
    let (d, t) = primed(9, 4);
    let x0 = d.block_input(&t, 17);
    let mut ids = vec![TINY_MASK; 8];
    ids[0] = 17;
    assert_eq!(bits(&x0), bits(&t.embed(&ids)));
    let h = d.cfg.hidden;
    for r in 2..8 {
        assert_eq!(
            bits(&x0[h..2 * h]),
            bits(&x0[r * h..(r + 1) * h]),
            "mask rows equal"
        );
    }
    // The mask id is read from the config: another id gives another block.
    let mut other = d.clone();
    other.cfg.mask_id = TINY_MASK - 1;
    assert_ne!(
        bits(&other.draft(&t, 17, 4, 7).hidden),
        bits(&d.draft(&t, 17, 4, 7).hidden)
    );
    // Rows are the target's normed embedding for an Inkling-shaped target, raw for an uncapped raw target.
    let (g, gt) = tiny_twin(raw_uncapped_facts(), 9);
    let raw = ops::cpu::gather_rows(&gt.embed, h, &ids, 1);
    assert_eq!(bits(&g.block_input(&gt, 17)), bits(&raw));
    assert_ne!(
        bits(&d.block_input(&t, 17)),
        bits(&ops::cpu::gather_rows(&t.embed, h, &ids, 1))
    );
}

#[test]
fn soft_cap_comes_after_the_correction() {
    // Two candidates: A (unary 100, edge 0) and B (unary 60, edge 5).
    let after = Some(Softcap {
        cap: 30.0,
        mode: SoftcapMode::AfterCorrection,
    });
    let before = Some(Softcap {
        cap: 30.0,
        mode: SoftcapMode::BeforeCorrection,
    });
    // After: cap(100) = 29.92 > cap(65) = 29.25 → A. Before: cap(100) = 29.92 < cap(60) + 5 = 33.92 → B.
    assert!(score(100.0, 0.0, after) > score(60.0, 5.0, after));
    assert!(score(100.0, 0.0, before) < score(60.0, 5.0, before));
    assert_eq!(score(60.0, 5.0, after), softcap(65.0, 30.0));
    assert_eq!(score(60.0, 5.0, None), 65.0);

    // On the tiny drafter every chain score is cap(unary + edge) of the chosen predecessor, and within ±30.
    let (d, t) = primed(10, 30);
    let dr = d.draft(&t, 5, 30, 7);
    let (k, rank) = (dr.readout.k, d.cfg.selector_rank);
    let mut pred = 5u32;
    for s in 0..7 {
        for c in 0..k {
            let e = edge(
                &d.w,
                pred,
                &dr.readout.hp[s * rank..(s + 1) * rank],
                dr.readout.cand[s * k + c],
            );
            let want = softcap(ops::cpu::fadd(dr.readout.unary[s * k + c], e), 30.0);
            assert_eq!(
                dr.chain.scores[s * k + c].to_bits(),
                want.to_bits(),
                "slot {s} cand {c}"
            );
            assert!(want.abs() <= 30.0);
        }
        pred = dr.chain.tokens[s];
    }
}

#[test]
fn chain_is_the_selectors_best_path() {
    for (facts, name) in [
        (inkling_like_facts(), "inkling-like"),
        (raw_uncapped_facts(), "raw-uncapped"),
    ] {
        for seed in 0..6u64 {
            let (mut d, t) = tiny_twin(facts.clone(), 100 + seed);
            for p in 0..(10 + seed) {
                d.commit_taps(p, &t.taps(p * 7 + seed));
            }
            let anchor = 10 + seed;
            let root = (seed * 37 % 250) as u32;
            let hidden = block(&d.cfg, &d.w, &d.ring, &d.block_input(&t, root), anchor);
            let r = readout(&d.cfg, &d.w, &t, &hidden, 7);
            let cap = t.facts().softcap;
            let lat = lattice(&d.w, &r, root, cap);
            let best = follow(&lat, r.m, r.k);
            let ch = chain(&d.w, &r, root, cap);
            assert_eq!(ch.index, best, "{name} seed {seed}");
            let tokens: Vec<u32> = best
                .iter()
                .enumerate()
                .map(|(s, &i)| r.cand[s * r.k + i])
                .collect();
            assert_eq!(ch.tokens, tokens);
            // Cutting the round to m slots keeps the first m steps.
            for m in 1..7 {
                assert_eq!(
                    d.draft(&t, root, anchor, m).chain.tokens,
                    ch.tokens[..m].to_vec(),
                    "{name} m={m}"
                );
            }
            if cap.is_none() {
                // Without a cap a score is unary + edge.
                let e = edge(&d.w, root, &r.hp[..d.cfg.selector_rank], r.cand[0]);
                assert_eq!(lat[0], ops::cpu::fadd(r.unary[0], e));
            }
        }
    }
}

#[test]
fn proposers() {
    let (mut d, t) = primed(11, 0);
    for p in 0..6 {
        Proposer::commit(&mut d, p, &t.taps(p));
    }
    let want = d.draft(&t, 8, 6, 5).chain.tokens;
    assert_eq!(d.propose(&t, 8, 6, 5), want);
    assert_eq!(d.propose(&t, 8, 6, 0), Vec::<u32>::new());
    assert_eq!(d.propose(&t, 8, 6, 99).len(), 7, "at most block − 1");

    let mut s = ScriptedDrafter::new(vec![vec![1, 2, 3, 4], vec![9]]);
    Proposer::commit(&mut s, 0, &[]);
    assert_eq!(s.propose(&t, 5, 1, 2), vec![1, 2]);
    assert_eq!(s.propose(&t, 6, 3, 7), vec![9]);
    assert_eq!(s.propose(&t, 6, 4, 7), Vec::<u32>::new());
    assert_eq!(s.calls, vec![(5, 1, 2), (6, 3, 7), (6, 4, 7)]);
    assert_eq!((s.commits.clone(), s.remaining()), (vec![0], 0));
}
