//! : the store (§6.1, §6.2) with the convs and the attention on it. A step of up to 8 tentative rows
//! then a commit of `a` rows leaves the bytes `a` plain steps leave, for every `a` in 0..=8; a prefill of N rows
//! leaves the bytes of N steps; cutting the store and re-appending the same rows gives the same bytes.

#![cfg(target_os = "macos")]

mod gpu;

use gpu::*;
use gpu_rt::Elem;
use model_inkling2::attend::{self, AttnIn, Geometry};
use model_inkling2::small::Conv;
use model_inkling2::store::{Store, StoreSpec, Tail};

const W: u32 = 64; // 2 key heads × 32
const HID: u32 = 96;
const WINDOW: u32 = 16;
const VISITS: usize = 2; // visit 0 sliding, visit 1 full

/// A visit's saved ring (K, V bytes) and tails.
type Saved = (usize, Vec<u8>, Vec<u8>, Vec<Vec<u8>>);

fn spec() -> StoreSpec {
    StoreSpec {
        full: vec![false, true],
        kv_width: W,
        hidden: HID,
        conv_k: 4,
        window: WINDOW,
        spare: 8,
        capacity: 128,
        elem: Elem::BF16,
    }
}

fn geo(v: usize) -> Geometry {
    Geometry {
        hq: 6,
        hkv: 2,
        hd: 32,
        dr: 4,
        rel_len: if v == 0 { WINDOW } else { 24 },
        window: if v == 0 { WINDOW } else { 0 },
        scale: (1.0 / 32f64.sqrt()) as f32,
    }
}

/// Fixed weights of both visits.
struct Weights {
    /// Sliding: static `[W][4]` for K and V; full: `static_w` `[4][W]`.
    kw: [V; VISITS],
    vw: [V; VISITS],
    aw: V,
    mw: V,
    relp: [V; VISITS],
}

fn weights() -> Weights {
    let st = |s| upload(Elem::BF16, &values(s, (W * 4) as usize, Elem::BF16, 0.4));
    Weights {
        kw: [st(1), st(2)],
        vw: [st(3), st(4)],
        aw: upload(Elem::BF16, &values(5, (HID * 4) as usize, Elem::BF16, 0.4)),
        mw: upload(Elem::BF16, &values(6, (HID * 4) as usize, Elem::BF16, 0.4)),
        relp: [
            upload(
                Elem::BF16,
                &values(7, (4 * WINDOW) as usize, Elem::BF16, 0.3),
            ),
            upload(Elem::BF16, &values(8, 4 * 24, Elem::BF16, 0.3)),
        ],
    }
}

/// Inputs of rows `p0 .. p0 + n` for visit `v`, each made from its position alone.
fn inputs(v: usize, p0: u32, n: u32, what: u64, width: usize, scale: f32) -> V {
    let vals: Vec<f32> = (p0..p0 + n)
        .flat_map(|p| {
            values(
                u64::from(p) * 64 + v as u64 * 16 + what,
                width,
                Elem::F32,
                scale,
            )
        })
        .collect();
    upload(Elem::F32, &vals)
}

/// One step (`step: true`, then a commit of `keep`) or prefill of `n` rows: per visit the K and V convs, `put`, the
/// attention, the two output convs. Returns every output's bytes.
fn advance(s: &mut Store<B>, w: &Weights, n: u32, step: bool, keep: u32) -> Vec<Vec<u8>> {
    let p0 = if step {
        s.begin_step(n).unwrap()
    } else {
        s.begin_prefill(n).unwrap()
    };
    let mut outs = Vec::new();
    for v in 0..VISITS {
        let g = geo(v);
        let kin = inputs(v, p0, n, 1, W as usize, 1.0);
        let vin = inputs(v, p0, n, 2, W as usize, 1.0);
        let pk = inputs(v, p0, n, 3, 8, 0.3);
        let pv = inputs(v, p0, n, 4, 8, 0.3);
        let ain = inputs(v, p0, n, 5, HID as usize, 1.0);
        let min = inputs(v, p0, n, 6, HID as usize, 1.0);
        let q = inputs(v, p0, n, 7, 6 * 32, 1.0);
        let r = inputs(v, p0, n, 8, 6 * 4, 1.0);
        let sink = inputs(v, p0, n, 9, 6, 1.0);
        let k = zeros(Elem::F32, (n * W) as usize);
        let vv = zeros(Elem::F32, (n * W) as usize);
        let o = zeros(Elem::F32, (n * 6 * 32) as usize);
        let a = zeros(Elem::BF16, (n * HID) as usize);
        let m = zeros(Elem::BF16, (n * HID) as usize);
        run(|b| {
            let (kc, vc) = if v == 0 {
                (Conv::Static { w: &w.kw[v] }, Conv::Static { w: &w.vw[v] })
            } else {
                (
                    Conv::Dynamic {
                        w: &w.kw[v],
                        proj: &pk,
                        heads: 2,
                    },
                    Conv::Dynamic {
                        w: &w.vw[v],
                        proj: &pv,
                        heads: 2,
                    },
                )
            };
            s.conv(kit(), b, v, Tail::KIn, kc, &kin, &k).unwrap();
            s.conv(kit(), b, v, Tail::VIn, vc, &vin, &vv).unwrap();
            let src = s.put(kit(), b, v, &k, &vv).unwrap();
            let inp = AttnIn {
                q: &q,
                r: &r,
                relp: &w.relp[v],
                sink: &sink,
                gate: None,
            };
            if step {
                attend::decode(kit(), b, &g, &src, &inp, p0, n, &o).unwrap();
            } else {
                attend::prefill(kit(), b, &g, &src, &inp, p0, n, &o).unwrap();
            }
            s.conv(
                kit(),
                b,
                v,
                Tail::AttnOut,
                Conv::Static { w: &w.aw },
                &ain,
                &a,
            )
            .unwrap();
            s.conv(
                kit(),
                b,
                v,
                Tail::MlpOut,
                Conv::Static { w: &w.mw },
                &min,
                &m,
            )
            .unwrap();
        });
        outs.extend([k, vv, o, a, m].iter().map(read_bytes));
    }
    run(|b| s.commit(kit(), b, if step { keep } else { n }).unwrap());
    outs
}

/// Per output kind, the bytes of rows `0..rows` of `advance`'s outputs (an output's rows are contiguous).
fn first_rows(outs: &[Vec<u8>], n: u32, rows: u32) -> Vec<Vec<u8>> {
    outs.iter()
        .map(|o| o[..o.len() / n as usize * rows as usize].to_vec())
        .collect()
}

/// The committed state's bytes at length `len`: full rows `0..len`, the ring rows of the window, every tail.
fn state(s: &Store<B>, len: u32) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for v in 0..VISITS {
        let (k, vv) = s.kv(v);
        let es = 2;
        let wb = W as usize * es;
        for buf in [k, vv] {
            let all = read_bytes(buf);
            if v == 1 {
                out.push(all[..len as usize * wb].to_vec());
            } else {
                let lo = len.saturating_sub(WINDOW);
                for p in lo..len {
                    let slot = s.ring_slot(p) as usize;
                    out.push(all[slot * wb..(slot + 1) * wb].to_vec());
                }
            }
        }
        for t in Tail::ALL {
            out.push(read_bytes(s.tail(v, t)));
        }
    }
    out
}

fn fresh() -> Store<B> {
    Store::new(&*backend(), spec()).unwrap()
}

#[test]
fn tentative_rows_then_commit_of_a_equal_a_plain_steps() {
    let w = weights();
    for l0 in [3u32, 20, 45] {
        for a in 0..=8u32 {
            // Plain: `a` single steps.
            let mut plain = fresh();
            advance(&mut plain, &w, l0, false, 0);
            let mut steps: Vec<Vec<Vec<u8>>> = Vec::new();
            for _ in 0..a {
                steps.push(advance(&mut plain, &w, 1, true, 1));
            }
            // Tentative: one step of 8, commit `a`.
            let mut tent = fresh();
            advance(&mut tent, &w, l0, false, 0);
            let batch = advance(&mut tent, &w, 8, true, a);
            assert_eq!(plain.len(), l0 + a);
            assert_eq!(tent.len(), l0 + a);
            for (i, one) in steps.iter().enumerate() {
                let rows_i: Vec<Vec<u8>> = first_rows(&batch, 8, i as u32 + 1)
                    .iter()
                    .zip(first_rows(&batch, 8, i as u32))
                    .map(|(upto, before)| upto[before.len()..].to_vec())
                    .collect();
                assert_eq!(
                    &rows_i, one,
                    "l0 {l0} a {a}: row {i} of the step vs plain step {i}"
                );
            }
            assert_eq!(
                state(&plain, l0 + a),
                state(&tent, l0 + a),
                "l0 {l0} a {a}: committed state"
            );
            // The next step reads the same.
            assert_eq!(
                advance(&mut plain, &w, 3, true, 3),
                advance(&mut tent, &w, 3, true, 3),
                "l0 {l0} a {a}: the next step"
            );
        }
    }
}

#[test]
fn prefill_of_n_rows_equals_n_steps_and_chunks_agree() {
    let w = weights();
    let n = 37;
    let mut pre = fresh();
    let p = advance(&mut pre, &w, n, false, 0);
    let mut chunked = fresh();
    let c1 = advance(&mut chunked, &w, 13, false, 0);
    let c2 = advance(&mut chunked, &w, n - 13, false, 0);
    let mut steps = fresh();
    let mut s_outs: Vec<Vec<Vec<u8>>> = Vec::new();
    for _ in 0..n {
        s_outs.push(advance(&mut steps, &w, 1, true, 1));
    }
    for (kind, out) in p.iter().enumerate() {
        let one: Vec<u8> = s_outs.iter().flat_map(|o| o[kind].clone()).collect();
        assert_eq!(out, &one, "output {kind}: prefill vs steps");
        let ch: Vec<u8> = c1[kind].iter().chain(&c2[kind]).copied().collect();
        assert_eq!(out, &ch, "output {kind}: one prefill vs two");
    }
    assert_eq!(state(&pre, n), state(&steps, n));
    assert_eq!(state(&pre, n), state(&chunked, n));
}

#[test]
fn cut_and_reappend_gives_the_same_bytes() {
    let w = weights();
    let l1 = 25;
    let mut s = fresh();
    advance(&mut s, &w, l1, false, 0);
    // What a checkpoint at l1 keeps: the rings and tails (the full store is cut, not saved).
    let saved: Vec<Saved> = (0..VISITS)
        .map(|v| {
            let (k, vv) = s.kv(v);
            let tails = Tail::ALL
                .iter()
                .map(|&t| read_bytes(s.tail(v, t)))
                .collect();
            (v, read_bytes(k), read_bytes(vv), tails)
        })
        .collect();
    let before = state(&s, l1);
    let append = |s: &mut Store<B>| {
        let mut o = advance(s, &w, 6, false, 0);
        o.extend(advance(s, &w, 4, true, 4));
        o.extend(advance(s, &w, 8, true, 2));
        o
    };
    let first = append(&mut s);
    let after = state(&s, s.len());
    let end = s.len();
    s.cut(l1).unwrap();
    assert_eq!(s.len(), l1);
    for (v, kb, vb, tails) in &saved {
        let (k, vv) = s.kv(*v);
        // Only the ring is restored; the full store keeps its bytes past l1 (dead, then overwritten).
        if *v == 0 {
            write_bytes(k, kb);
            write_bytes(vv, vb);
        }
        for (t, b) in Tail::ALL.iter().zip(tails) {
            write_bytes(s.tail(*v, *t), b);
        }
    }
    assert_eq!(state(&s, l1), before);
    let second = append(&mut s);
    assert_eq!(s.len(), end);
    assert_eq!(first, second, "outputs after re-append");
    assert_eq!(state(&s, end), after, "state after re-append");
}

#[test]
fn the_store_refuses_out_of_order_use() {
    let w = weights();
    let mut s = fresh();
    assert!(s.begin_step(9).is_err(), "more than the spare rows");
    assert!(s.begin_step(0).is_err());
    s.begin_step(2).unwrap();
    assert!(s.begin_step(1).is_err(), "a step is open");
    assert!(s.cut(0).is_err(), "cut inside a step");
    run(|b| assert!(s.commit(kit(), b, 3).is_err(), "commit more than the step"));
    run(|b| s.commit(kit(), b, 0).unwrap());
    advance(&mut s, &w, 10, false, 0);
    assert!(s.cut(11).is_err(), "cut past the length");
    assert!(s.begin_prefill(119).is_err(), "past the capacity");
    let k = zeros(Elem::F32, W as usize);
    run(|b| assert!(s.put(kit(), b, 0, &k, &k).is_err(), "put with nothing open"));
}

#[test]
fn inkling2_mini_store_bill() {
    let spec = StoreSpec::inkling2_mini(262_144);
    assert_eq!(spec.full.iter().filter(|&&f| f).count(), 8);
    assert!(spec.full[5] && spec.full[47] && !spec.full[0] && !spec.full[46]);
    // §6.1: full K/V 8 GiB, rings 162.5 MiB (1024 + 16 spare), tails (with 16 staging rows each) under 24 MiB.
    let kv_full = 8u64 * 262_144 * 1024 * 2 * 2;
    let rings = 40u64 * 1040 * 1024 * 2 * 2;
    assert_eq!(kv_full, 8 << 30);
    let tails = spec.bytes() - kv_full - rings;
    assert!(rings / (1 << 20) == 162, "{rings}");
    assert_eq!(tails, 48 * 4 * (3 + 16) * (1024 + 1024 + 2304 + 2304));
}
