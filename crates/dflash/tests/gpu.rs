//! GPU drafter against its CPU twin on the tiny drafter across both target configurations.
//!
//! Bars (notes §8, E6 §5.2): bytes for the context path, every fresh kernel but `block_attend`, the readout (head
//! logits, top k, hidden projection), the edges and the chain. `block_attend`'s `exp` is `precise::exp`, within an ulp
//! of the twin's correctly rounded one, so attention is held to one BF16 ulp per element, and whole layers and blocks
//! (where such an ulp travels on) to a relative RMS of 2^-8 against the twin. A block of one row attends to one key
//! (`exp(0) = 1` on both sides), so it is bytes. Row cuts and ring cuts are bytes against the GPU itself.

#![cfg(target_os = "macos")]

use std::sync::{Arc, OnceLock};

use dflash::kernels::{self, Heads, Kit, RingKeys};
use dflash::select::ReadoutBufs;
use dflash::testkit::tiny::{inkling_like_facts, raw_uncapped_facts};
use dflash::testkit::{TinyGpuTarget, TinyTarget, tiny_gpu};
use dflash::twin::TwinDrafter;
use dflash::twin::forward::{block, context_entry, encode, layer};
use dflash::twin::math::{Keys, attend_row, conv2tap, rope, rope_table, softcap};
use dflash::twin::select::{chain, edge, follow, lattice, readout};
use dflash::{DraftTarget, GpuDrafter, GpuProposer, GpuRing, Proposer, TargetFacts};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, MetalBatch, ScratchPool, View, metal};
use ops::Ops;

type B = MetalBackend;
type V = View<B>;

fn backend() -> Arc<B> {
    static B: OnceLock<Arc<MetalBackend>> = OnceLock::new();
    B.get_or_init(|| Arc::new(metal().expect("a Metal device")))
        .clone()
}

fn kit() -> Kit<B> {
    static K: OnceLock<Kit<MetalBackend>> = OnceLock::new();
    K.get_or_init(|| {
        Kit::new(Arc::new(
            Ops::new(backend(), ScratchPool::default()).expect("ops"),
        ))
    })
    .clone()
}

fn run<T>(f: impl FnOnce(&mut MetalBatch) -> T) -> T {
    let b = backend();
    let mut batch = b.begin();
    let t = f(&mut batch);
    b.wait(b.commit(batch)).expect("the batch ran");
    t
}

fn upload(elem: Elem, v: &[f32]) -> V {
    let bytes = host::encode_f32(elem, v);
    let b = backend();
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, elem, v.len() as u64)
}

fn zeros(elem: Elem, len: usize) -> V {
    View::new(
        backend()
            .alloc((len * elem.size()).max(4) as u64, BufKind::Scratch)
            .unwrap(),
        elem,
        len as u64,
    )
}

fn read(v: &V) -> Vec<f32> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    host::decode_f32(v.elem, &out)
}

fn read_u32(v: &V) -> Vec<u32> {
    let mut out = vec![0u8; v.bytes() as usize];
    backend().read(&v.buf, v.offset, &mut out).unwrap();
    host::bytes_u32(&out)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[track_caller]
fn same(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
        panic!(
            "{what}: element {i} of {}: GPU {} vs twin {}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

/// BF16 ulps between two BF16 values (as f32).
fn bf16_ulps(a: f32, b: f32) -> u32 {
    let key = |v: f32| {
        let u = v.to_bits() >> 16;
        if u & 0x8000 != 0 {
            0x8000 - (u & 0x7FFF)
        } else {
            0x8000 + u
        }
    };
    key(a).abs_diff(key(b))
}

/// Relative RMS of `got` against `want`, and the share of byte-equal elements.
fn rel_rms(got: &[f32], want: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut e, mut s, mut eq) = (0f64, 0f64, 0usize);
    for (g, w) in got.iter().zip(want) {
        assert!(g.is_finite(), "non-finite output");
        e += (f64::from(*g) - f64::from(*w)).powi(2);
        s += f64::from(*w).powi(2);
        eq += usize::from(g.to_bits() == w.to_bits());
    }
    (
        (e / s.max(1e-300)).sqrt(),
        eq as f64 / got.len().max(1) as f64,
    )
}

const BLOCK_BAR: f64 = 1.0 / 256.0;

struct Tiny {
    twin: TwinDrafter,
    target: TinyTarget,
    gpu: GpuDrafter<B>,
    gtarget: TinyGpuTarget<B>,
}

fn tiny(facts: TargetFacts, seed: u64) -> Tiny {
    let (twin, target, gpu, gtarget) = tiny_gpu(kit(), facts, seed).expect("tiny gpu");
    Tiny {
        twin,
        target,
        gpu,
        gtarget,
    }
}

fn both_targets() -> [(&'static str, TargetFacts); 2] {
    [
        ("inkling", inkling_like_facts()),
        ("raw-uncapped", raw_uncapped_facts()),
    ]
}

/// Taps of positions `pos..pos + n` (`t.taps(seed_of(p))`), concatenated.
fn taps(t: &TinyTarget, pos: u64, n: usize, salt: u64) -> Vec<f32> {
    (0..n as u64)
        .flat_map(|i| t.taps((pos + i) ^ salt))
        .collect()
}

/// Append host taps to the GPU ring in one batch.
fn gpu_append(d: &GpuDrafter<B>, ring: &mut GpuRing<B>, taps: &[f32], n: usize, pos: u64) {
    let v = upload(Elem::BF16, taps);
    run(|b| d.append(b, ring, &v, n, pos).unwrap());
}

/// Every held position's K and V of every layer, as the twin's ring entries.
fn gpu_ring_rows(ring: &GpuRing<B>, layers: usize, kvw: usize) -> Vec<Vec<(Vec<f32>, Vec<f32>)>> {
    let ks: Vec<Vec<f32>> = (0..layers).map(|l| read(&ring.k(l))).collect();
    let vs: Vec<Vec<f32>> = (0..layers).map(|l| read(&ring.v(l))).collect();
    (0..ring.len())
        .map(|i| {
            let s = ring.slot(ring.base() + i as u64);
            (0..layers)
                .map(|l| {
                    (
                        ks[l][s * kvw..(s + 1) * kvw].to_vec(),
                        vs[l][s * kvw..(s + 1) * kvw].to_vec(),
                    )
                })
                .collect()
        })
        .collect()
}

#[track_caller]
fn same_ring(tw: &TwinDrafter, g: &GpuRing<B>, what: &str) {
    let cfg = &tw.cfg;
    assert_eq!(
        (g.base(), g.len()),
        (tw.ring.base(), tw.ring.len()),
        "{what}: run"
    );
    let rows = gpu_ring_rows(g, cfg.num_layers, cfg.kv_width());
    for (i, e) in rows.iter().enumerate() {
        let want = tw.ring.get(i);
        for l in 0..cfg.num_layers {
            same(
                &e[l].0,
                &want[l].0,
                &format!("{what}: K pos {} layer {l}", g.base() + i as u64),
            );
            same(
                &e[l].1,
                &want[l].1,
                &format!("{what}: V pos {} layer {l}", g.base() + i as u64),
            );
        }
    }
}

#[test]
fn context_path_is_the_twins_bytes() {
    for (name, facts) in both_targets() {
        let mut t = tiny(facts, 3);
        let mut ring = t.gpu.new_ring().unwrap();
        // One token, then 9 in one batch, at positions far from 0 so the RoPE angles are large.
        let p0 = 70_000u64;
        let tp = taps(&t.target, p0, 10, 0);
        gpu_append(&t.gpu, &mut ring, &tp[..t.twin.cfg.tap_row()], 1, p0);
        gpu_append(&t.gpu, &mut ring, &tp[t.twin.cfg.tap_row()..], 9, p0 + 1);
        for i in 0..10 {
            let row = &tp[i * t.twin.cfg.tap_row()..(i + 1) * t.twin.cfg.tap_row()];
            t.twin.commit_taps(p0 + i as u64, row);
        }
        same_ring(&t.twin, &ring, name);
        // The twin's pieces, for the record: enc and one entry.
        let enc = encode(&t.twin.cfg, &t.twin.w, &tp[..t.twin.cfg.tap_row()]);
        let e = context_entry(&t.twin.cfg, &t.twin.w, &enc, p0);
        assert_eq!(&e, t.twin.ring.get(0));
    }
}

#[test]
fn ring_edges_at_the_window() {
    let mut t = tiny(inkling_like_facts(), 5);
    let cfg = t.twin.cfg.clone();
    let cap = cfg.ring_rows();
    assert_eq!(cap, 2047);
    let mut ring = t.gpu.new_ring().unwrap();
    // 2,047 + 9 tokens from 100, in uneven batches: the ring wraps its physical rows and drops the oldest 9.
    let n = cap + 9;
    let tp = taps(&t.target, 100, n, 0);
    let tr = cfg.tap_row();
    let mut at = 0usize;
    for chunk in [1usize, 700, 1, 1000, 353, 1] {
        gpu_append(
            &t.gpu,
            &mut ring,
            &tp[at * tr..(at + chunk) * tr],
            chunk,
            100 + at as u64,
        );
        at += chunk;
    }
    assert_eq!(at, n);
    for i in 0..n {
        t.twin
            .commit_taps(100 + i as u64, &tp[i * tr..(i + 1) * tr]);
    }
    assert_eq!(
        (ring.base(), ring.len(), ring.end()),
        (109, cap, 100 + n as u64)
    );
    same_ring(&t.twin, &ring, "wrapped");

    // One batch longer than the ring keeps only the last `cap` rows.
    let mut long = t.gpu.new_ring().unwrap();
    gpu_append(&t.gpu, &mut long, &tp, n, 100);
    same_ring(&t.twin, &long, "one long batch");

    // A block at the anchor: row 0 sees all 2,047 ring rows, row t the newest 2,047 − t (twin bar), and a gap drafts
    // blind on both sides.
    let anchor = 100 + n as u64;
    for (what, a) in [("full ring", anchor), ("gap", anchor + 3)] {
        let x0 = t.target.embed(&[7, 298, 298, 298, 298, 298, 298, 298]);
        let want = block(&cfg, &t.twin.w, &t.twin.ring, &x0, a);
        let xv = upload(Elem::BF16, &x0);
        let out = zeros(Elem::BF16, 8 * cfg.hidden);
        run(|b| t.gpu.block(b, &ring, &xv, 8, 8, a, &out).unwrap());
        let got = read(&out);
        let (r, eq) = rel_rms(&got, &want);
        println!(
            "block at the window ({what}): rel RMS {r:.2e}, {:.1}% byte-equal",
            eq * 100.0
        );
        assert!(r <= BLOCK_BAR, "{what}: {r:e}");
    }
}

#[test]
fn cut_and_re_append_gives_the_same_bytes() {
    let t = tiny(inkling_like_facts(), 7);
    let tr = t.twin.cfg.tap_row();
    let tp = taps(&t.target, 0, 40, 0);
    let mut ring = t.gpu.new_ring().unwrap();
    gpu_append(&t.gpu, &mut ring, &tp, 40, 0);
    let before = gpu_ring_rows(&ring, 2, t.twin.cfg.kv_width());
    let snap = run(|b| ring.snapshot(&t.gpu.kit, b).unwrap());

    // Rewind to 25, append other tokens there (a rejected path), rewind again, re-append the real ones.
    ring.cut(25);
    assert_eq!((ring.base(), ring.len()), (0, 25));
    let other = taps(&t.target, 25, 15, 0xABCD);
    gpu_append(&t.gpu, &mut ring, &other, 15, 25);
    assert_ne!(gpu_ring_rows(&ring, 2, t.twin.cfg.kv_width()), before);
    ring.cut(25);
    gpu_append(&t.gpu, &mut ring, &tp[25 * tr..], 15, 25);
    assert_eq!(
        gpu_ring_rows(&ring, 2, t.twin.cfg.kv_width()),
        before,
        "re-append"
    );

    // A cut below the base empties it; an append that does not continue the run starts a new run.
    ring.cut(0);
    assert!(ring.is_empty());
    gpu_append(&t.gpu, &mut ring, &tp[..5 * tr], 5, 0);
    gpu_append(&t.gpu, &mut ring, &tp[10 * tr..11 * tr], 1, 10);
    assert_eq!((ring.base(), ring.len()), (10, 1));

    // Restore from the snapshot: the bytes and the run come back.
    run(|b| ring.restore(&t.gpu.kit, b, &snap).unwrap());
    assert_eq!((ring.base(), ring.len()), (0, 40));
    assert_eq!(
        gpu_ring_rows(&ring, 2, t.twin.cfg.kv_width()),
        before,
        "restore"
    );
    assert_eq!(dflash::ring_bytes_per_token(&t.twin.cfg), 2 * 2 * 32 * 2);
}

#[test]
fn conv2tap_rope_silu_are_the_twins_bytes() {
    let cfg = tiny(inkling_like_facts(), 1).twin.cfg;
    let (h, rows) = (cfg.hidden, 8usize);
    let mut rng = dflash::testkit::Rng::new(11);
    let mut vals = |n: usize, mean: f64, sd: f64| -> Vec<f32> {
        (0..n)
            .map(|_| f32::from_bits(u32::from(rng.bf16(mean, sd)) << 16))
            .collect()
    };
    let x = vals(rows * h, 0.0, 1.0);
    let res = vals(rows * h, 0.0, 1.0);
    let delta = vals(rows * cfg.conv_projection_rows(), 0.0, 0.3);
    let base = vals(4 * h, 0.5, 0.5);
    let (xv, rv, dv, bv) = (
        upload(Elem::BF16, &x),
        upload(Elem::BF16, &res),
        upload(Elem::BF16, &delta),
        upload(Elem::BF16, &base),
    );
    for side in 0..2u32 {
        for r in [1usize, 3, 8] {
            for resid in [false, true] {
                let out = zeros(Elem::BF16, r * h);
                let rs = rv.slice(0, (r * h) as u64);
                run(|b| {
                    kernels::conv2tap(
                        &kit(),
                        b,
                        &xv.slice(0, (r * h) as u64),
                        r as u32,
                        h as u32,
                        cfg.conv_group as u32,
                        &dv,
                        &bv,
                        side,
                        resid.then_some(&rs),
                        &out,
                    )
                    .unwrap()
                });
                let dr = &delta[..r * cfg.conv_projection_rows()];
                let mut want =
                    conv2tap(&x[..r * h], r, h, cfg.conv_group, dr, &base, side as usize);
                if resid {
                    want = ops::cpu::add(&res[..r * h], &want, Elem::BF16);
                }
                same(
                    &read(&out),
                    &want,
                    &format!("conv2tap side {side} rows {r} resid {resid}"),
                );
            }
        }
    }
    // RoPE at large positions into ring rows that wrap.
    let (heads, hd) = (cfg.kv_heads, cfg.head_dim);
    let q = vals(rows * heads * hd, 0.0, 2.0);
    let pos = 1_000_003u64;
    let mut want = q.clone();
    for t in 0..rows {
        let table = rope_table(cfg.rope_theta, hd, pos + t as u64);
        rope(
            &mut want[t * heads * hd..(t + 1) * heads * hd],
            heads,
            hd,
            &table,
        );
    }
    let cap = 11usize;
    let out = zeros(Elem::BF16, cap * heads * hd);
    let qv = upload(Elem::BF16, &q);
    run(|b| {
        let k = kit();
        let (cs, sn) = kernels::rope_tables(&k, b, cfg.rope_theta, hd, pos, rows).unwrap();
        kernels::rope(
            &k,
            b,
            &qv,
            rows as u32,
            heads as u32,
            hd as u32,
            &cs,
            &sn,
            6,
            cap as u32,
            &out,
        )
        .unwrap()
    });
    let got = read(&out);
    for t in 0..rows {
        let s = (6 + t) % cap;
        same(
            &got[s * heads * hd..(s + 1) * heads * hd],
            &want[t * heads * hd..(t + 1) * heads * hd],
            &format!("rope row {t}"),
        );
    }
    // SiLU · up, over every BF16 bit pattern of the gate.
    let g: Vec<f32> = (0..=u16::MAX)
        .map(|b| f32::from_bits(u32::from(b) << 16))
        .collect();
    let u = vals(g.len(), 0.0, 3.0);
    let out = zeros(Elem::BF16, g.len());
    let (gv, uv) = (upload(Elem::BF16, &g), upload(Elem::BF16, &u));
    run(|b| kernels::silu_mul(&kit(), b, &gv, &uv, &out).unwrap());
    let want: Vec<f32> = ops::cpu::silu_bf16(&g)
        .iter()
        .zip(&u)
        .map(|(&a, &b)| ops::cpu::round(Elem::BF16, ops::cpu::fmul(a, b)))
        .collect();
    let got = read(&out);
    for i in 0..g.len() {
        let (a, b) = (got[i], want[i]);
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "silu_mul at gate bits {i:#06x}: {a} vs {b}"
        );
    }
}

#[test]
fn block_attend_is_within_an_ulp() {
    let t = tiny(inkling_like_facts(), 13);
    let cfg = t.twin.cfg.clone();
    let mut rng = dflash::testkit::Rng::new(17);
    let mut vals = |n: usize, sd: f64| -> Vec<f32> {
        (0..n)
            .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, sd)) << 16))
            .collect()
    };
    let (qw, kvw) = (cfg.q_width(), cfg.kv_width());
    let heads = Heads {
        heads: cfg.heads as u32,
        kv_heads: cfg.kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        window: cfg.sliding_window as u32,
        is_causal: false,
    };
    let (mut worst, mut equal, mut total) = (0u32, 0usize, 0usize);
    // Ring lengths: none, a few, exactly the window − 1, wrapped physically.
    for (ring_len, base) in [(0usize, 0u64), (5, 40), (2047, 10_000)] {
        let cap = 2047usize;
        let rows = 8usize;
        let anchor = base + ring_len as u64;
        let rk = vals(cap * kvw, 2.0);
        let rv = vals(cap * kvw, 1.0);
        let q = vals(rows * qw, 2.0);
        let bk = vals(rows * kvw, 2.0);
        let bv = vals(rows * kvw, 1.0);
        let (rkv, rvv, qv, bkv, bvv) = (
            upload(Elem::BF16, &rk),
            upload(Elem::BF16, &rv),
            upload(Elem::BF16, &q),
            upload(Elem::BF16, &bk),
            upload(Elem::BF16, &bv),
        );
        for q_rows in [1usize, 5, 8] {
            let out = zeros(Elem::BF16, q_rows * qw);
            run(|b| {
                let keys = (ring_len > 0).then_some(RingKeys {
                    k: &rkv,
                    v: &rvv,
                    cap: cap as u32,
                    base,
                    len: ring_len as u32,
                });
                kernels::block_attend(
                    &kit(),
                    b,
                    &qv.slice(0, (q_rows * qw) as u64),
                    q_rows as u32,
                    &bkv,
                    &bvv,
                    rows as u32,
                    keys,
                    anchor,
                    heads,
                    &out,
                )
                .unwrap()
            });
            let got = read(&out);
            for r in 0..q_rows {
                let qpos = anchor + r as u64;
                let mut keys = Keys {
                    k: vec![],
                    v: vec![],
                };
                for i in 0..ring_len {
                    let p = base + i as u64;
                    if qpos - p < cfg.sliding_window as u64 {
                        let s = (p % cap as u64) as usize;
                        keys.k.push(&rk[s * kvw..(s + 1) * kvw]);
                        keys.v.push(&rv[s * kvw..(s + 1) * kvw]);
                    }
                }
                if r > 0 && ring_len == 2047 {
                    assert_eq!(keys.k.len(), 2047 - r, "row {r} sees the newest 2047 − {r}");
                }
                for j in 0..rows {
                    keys.k.push(&bk[j * kvw..(j + 1) * kvw]);
                    keys.v.push(&bv[j * kvw..(j + 1) * kvw]);
                }
                let want = attend_row(
                    &q[r * qw..(r + 1) * qw],
                    cfg.heads,
                    cfg.kv_heads,
                    cfg.head_dim,
                    &keys,
                );
                for (i, (&g, &w)) in got[r * qw..(r + 1) * qw].iter().zip(&want).enumerate() {
                    let u = bf16_ulps(g, w);
                    worst = worst.max(u);
                    equal += usize::from(u == 0);
                    total += 1;
                    assert!(u <= 1, "ring {ring_len} row {r} element {i}: {g} vs {w}");
                }
            }
        }
    }
    println!(
        "block_attend: worst {worst} BF16 ulp, {:.2}% byte-equal of {total}",
        100.0 * equal as f64 / total as f64
    );
}

#[test]
fn block_attend_causal_matches_twin() {
    let mut rng = dflash::testkit::Rng::new(29);
    let mut vals = |n: usize, sd: f64| -> Vec<f32> {
        (0..n)
            .map(|_| f32::from_bits(u32::from(rng.bf16(0.0, sd)) << 16))
            .collect()
    };
    // Test both generic HD=16 and fast-path HD=128 (Qwen4-35B-A3B-Dflash2: 16Q/2KV, HD=128).
    for (n_heads, n_kv, head_dim) in [(4usize, 2usize, 16usize), (16, 2, 128)] {
        let qw = n_heads * head_dim;
        let kvw = n_kv * head_dim;
        let window = 2048usize;
        let heads = Heads {
            heads: n_heads as u32,
            kv_heads: n_kv as u32,
            head_dim: head_dim as u32,
            window: window as u32,
            is_causal: true,
        };
        // Include ring_len=255 so chunk 1 has 0 visible keys for row t=0 (tests empty-chunk combine).
        for (ring_len, base) in [(0usize, 0u64), (5, 40), (255, 1000)] {
            let cap = 512usize;
            let rows = 8usize;
            let anchor = base + ring_len as u64;
            let rk = vals(cap * kvw, 1.5);
            let rv = vals(cap * kvw, 1.0);
            let q = vals(rows * qw, 1.5);
            let bk = vals(rows * kvw, 1.5);
            let bv = vals(rows * kvw, 1.0);
            let (rkv, rvv, qv, bkv, bvv) = (
                upload(Elem::BF16, &rk),
                upload(Elem::BF16, &rv),
                upload(Elem::BF16, &q),
                upload(Elem::BF16, &bk),
                upload(Elem::BF16, &bv),
            );
            for q_rows in [1usize, 5, 8] {
                let out = zeros(Elem::BF16, q_rows * qw);
                run(|b| {
                    let keys = (ring_len > 0).then_some(RingKeys {
                        k: &rkv,
                        v: &rvv,
                        cap: cap as u32,
                        base,
                        len: ring_len as u32,
                    });
                    kernels::block_attend(
                        &kit(),
                        b,
                        &qv.slice(0, (q_rows * qw) as u64),
                        q_rows as u32,
                        &bkv,
                        &bvv,
                        rows as u32,
                        keys,
                        anchor,
                        heads,
                        &out,
                    )
                    .unwrap()
                });
                let got = read(&out);
                for r in 0..q_rows {
                    let qpos = anchor + r as u64;
                    let mut keys = Keys {
                        k: vec![],
                        v: vec![],
                    };
                    for i in 0..ring_len {
                        let p = base + i as u64;
                        if qpos - p < window as u64 {
                            let s = (p % cap as u64) as usize;
                            keys.k.push(&rk[s * kvw..(s + 1) * kvw]);
                            keys.v.push(&rv[s * kvw..(s + 1) * kvw]);
                        }
                    }
                    // Causal: row r sees block keys 0..=r only.
                    for j in 0..=r {
                        keys.k.push(&bk[j * kvw..(j + 1) * kvw]);
                        keys.v.push(&bv[j * kvw..(j + 1) * kvw]);
                    }
                    let want = attend_row(&q[r * qw..(r + 1) * qw], n_heads, n_kv, head_dim, &keys);
                    for (i, (&g, &w)) in got[r * qw..(r + 1) * qw].iter().zip(&want).enumerate() {
                        assert!(
                            !g.is_nan(),
                            "causal HD={head_dim} ring={ring_len} row={r} elem={i} NaN"
                        );
                        let u = bf16_ulps(g, w);
                        let abs = (g - w).abs();
                        assert!(
                            u <= 1 || abs < 1e-5,
                            "causal HD={head_dim} ring={ring_len} row={r} elem={i}: {g} vs {w} ({u} ulp, abs={abs:.3e})"
                        );
                    }
                }
            }

            // Strict causal isolation: mutating future block rows 4..8 must change ZERO bits of rows 0..4!
            let mut bk_mut = bk.clone();
            let mut bv_mut = bv.clone();
            for v in &mut bk_mut[4 * kvw..] {
                *v = -*v * 3.0 + 1.0;
            }
            for v in &mut bv_mut[4 * kvw..] {
                *v = -*v * 5.0 - 2.0;
            }
            let (bkv2, bvv2) = (upload(Elem::BF16, &bk_mut), upload(Elem::BF16, &bv_mut));
            let out_a = zeros(Elem::BF16, rows * qw);
            let out_b = zeros(Elem::BF16, rows * qw);
            for (bkv_i, bvv_i, out_i) in [(&bkv, &bvv, &out_a), (&bkv2, &bvv2, &out_b)] {
                run(|b| {
                    let keys = (ring_len > 0).then_some(RingKeys {
                        k: &rkv,
                        v: &rvv,
                        cap: cap as u32,
                        base,
                        len: ring_len as u32,
                    });
                    kernels::block_attend(
                        &kit(),
                        b,
                        &qv,
                        rows as u32,
                        bkv_i,
                        bvv_i,
                        rows as u32,
                        keys,
                        anchor,
                        heads,
                        out_i,
                    )
                    .unwrap()
                });
            }
            let ra = read(&out_a);
            let rb = read(&out_b);
            assert_eq!(
                ra[..4 * qw].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rb[..4 * qw].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "causal HD={head_dim} ring={ring_len}: rows 0..4 leaked future block keys 4..8"
            );
            assert_ne!(
                ra[4 * qw..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                rb[4 * qw..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "causal HD={head_dim} ring={ring_len}: rows 4..8 should reflect mutated keys 4..8"
            );
        }
    }
}

#[test]
fn each_layer_and_the_block_match_the_twin() {
    for (name, facts) in both_targets() {
        let mut t = tiny(facts, 21);
        let cfg = t.twin.cfg.clone();
        let tp = taps(&t.target, 0, 30, 0);
        let mut ring = t.gpu.new_ring().unwrap();
        gpu_append(&t.gpu, &mut ring, &tp, 30, 0);
        for i in 0..30 {
            t.twin
                .commit_taps(i as u64, &tp[i * cfg.tap_row()..(i + 1) * cfg.tap_row()]);
        }
        let anchor = 30u64;
        let x0 = t.twin.block_input(&t.target, 11);
        // Each layer from the twin's own input.
        let mut x = x0.clone();
        for li in 0..cfg.num_layers {
            let want = layer(&cfg, &t.twin.w, &t.twin.ring, li, &x, anchor);
            let xv = upload(Elem::BF16, &x);
            let out = zeros(Elem::BF16, 8 * cfg.hidden);
            run(|b| t.gpu.layer(b, &ring, li, &xv, 8, 8, anchor, &out).unwrap());
            let got = read(&out);
            let (r, eq) = rel_rms(&got, &want);
            println!(
                "{name} layer {li}: rel RMS {r:.2e}, {:.1}% byte-equal",
                eq * 100.0
            );
            assert!(r <= BLOCK_BAR, "{name} layer {li}: {r:e}");
            x = want;
        }
        // The whole block, from the GPU's own embedding.
        let ids = [
            11u32,
            cfg.mask_id,
            cfg.mask_id,
            cfg.mask_id,
            cfg.mask_id,
            cfg.mask_id,
            cfg.mask_id,
            cfg.mask_id,
        ];
        let want = block(&cfg, &t.twin.w, &t.twin.ring, &x0, anchor);
        let out = zeros(Elem::BF16, 8 * cfg.hidden);
        let e = zeros(Elem::BF16, 8 * cfg.hidden);
        run(|b| {
            dflash::DraftTargetGpu::embed_gpu(&t.gtarget, &t.gpu.kit.ops, b, &ids, &e).unwrap();
            t.gpu.block(b, &ring, &e, 8, 8, anchor, &out).unwrap()
        });
        let got = read(&out);
        let (r, eq) = rel_rms(&got, &want);
        println!(
            "{name} block: rel RMS {r:.2e}, {:.1}% byte-equal",
            eq * 100.0
        );
        assert!(r <= BLOCK_BAR, "{name} block: {r:e}");
        // The embedding alone is bytes.
        same(&read(&e), &x0, &format!("{name} embedding"));
    }
}

#[test]
fn a_block_of_one_row_is_bytes() {
    // One query over one key: exp(0) = 1 on both sides, so the whole forward is the twin's bytes.
    for (name, facts) in both_targets() {
        let t = tiny(facts, 23);
        let ring = t.gpu.new_ring().unwrap();
        let x0 = t.target.embed(&[42]);
        let want = block(&t.twin.cfg, &t.twin.w, &t.twin.ring, &x0, 5);
        let xv = upload(Elem::BF16, &x0);
        let out = zeros(Elem::BF16, t.twin.cfg.hidden);
        run(|b| t.gpu.block(b, &ring, &xv, 1, 1, 5, &out).unwrap());
        let got = read(&out);
        same(&got, &want, &format!("{name}: block of one row"));
    }
}

#[test]
fn short_blocks_and_row_cuts() {
    let mut t = tiny(inkling_like_facts(), 29);
    let cfg = t.twin.cfg.clone();
    let tp = taps(&t.target, 0, 12, 0);
    let mut ring = t.gpu.new_ring().unwrap();
    gpu_append(&t.gpu, &mut ring, &tp, 12, 0);
    for i in 0..12 {
        t.twin
            .commit_taps(i as u64, &tp[i * cfg.tap_row()..(i + 1) * cfg.tap_row()]);
    }
    let h = cfg.hidden;
    // A block of fewer than 8 rows, against the twin's block of the same rows.
    for rows in [2usize, 3, 5] {
        let mut ids = vec![cfg.mask_id; rows];
        ids[0] = 9;
        let x0 = t.target.embed(&ids);
        let want = block(&cfg, &t.twin.w, &t.twin.ring, &x0, 12);
        let xv = upload(Elem::BF16, &x0);
        let out = zeros(Elem::BF16, rows * h);
        run(|b| t.gpu.block(b, &ring, &xv, rows, rows, 12, &out).unwrap());
        let got = read(&out);
        let (r, eq) = rel_rms(&got, &want);
        println!(
            "block of {rows} rows: rel RMS {r:.2e}, {:.1}% byte-equal",
            eq * 100.0
        );
        assert!(r <= BLOCK_BAR, "{rows} rows: {r:e}");
        // A round in a short block: the readout of rows − 1 slots.
        let d = t
            .gpu
            .draft_rows(&t.gtarget, &ring, 9, 12, rows, rows - 1)
            .unwrap();
        assert_eq!(d.chain.tokens.len(), rows - 1);
    }
    // Rows the round cannot use are not computed, and cutting them changes no byte of the rows it keeps.
    let x0 = t.twin.block_input(&t.target, 9);
    let xv = upload(Elem::BF16, &x0);
    let out = zeros(Elem::BF16, 8 * h);
    run(|b| t.gpu.block(b, &ring, &xv, 8, 8, 12, &out).unwrap());
    let full = read(&out);
    for out_rows in 1..8 {
        let out = zeros(Elem::BF16, out_rows * h);
        run(|b| t.gpu.block(b, &ring, &xv, 8, out_rows, 12, &out).unwrap());
        let got = read(&out);
        assert_eq!(got.len(), out_rows * h);
        same(
            &got,
            &full[..out_rows * h],
            &format!("{out_rows} rows out of 8"),
        );
    }
}

#[test]
fn top_vocab_is_ops_order_at_vocab_size() {
    // Inkling's valid vocabulary, k 16 and 4, with ties, NaN, ±0 and a run of equal maxima across stretches.
    for (n, k, rows) in [
        (200_058usize, 16usize, 7usize),
        (300, 4, 3),
        (4096, 16, 2),
        (4097, 16, 1),
        (16, 16, 1),
    ] {
        let mut rng = dflash::testkit::Rng::new(n as u64 + k as u64);
        let mut x: Vec<f32> = (0..rows * n).map(|_| rng.normal() as f32 * 3.0).collect();
        for r in 0..rows {
            let row = &mut x[r * n..(r + 1) * n];
            for i in (0..n).step_by(4093) {
                row[i] = 7.5; // equal maxima in several stretches
            }
            row[n / 2] = f32::NAN;
            row[n / 3] = -0.0;
            row[n / 3 + 1] = 0.0;
            if r == rows - 1 && n >= 64 {
                // −0 and +0 at the k-th place: equal keys, so the lower index (−0 here) is kept.
                for v in row.iter_mut() {
                    *v = -v.abs() - 1.0;
                }
                for v in row.iter_mut().skip(41).take(k - 1) {
                    *v = 2.0;
                }
                row[5] = -0.0;
                row[40] = 0.0;
                row[2] = f32::NAN;
            }
            if r == 0 {
                for v in row.iter_mut().take(n / 7) {
                    *v = (*v * 4.0).round() / 4.0; // many ties
                }
            }
        }
        let xv = upload(Elem::F32, &x);
        let (ids, vals) = (zeros(Elem::U32, rows * k), zeros(Elem::F32, rows * k));
        run(|b| {
            kernels::top_vocab(&kit(), b, &xv, rows as u32, n as u32, k as u32, &ids, &vals)
                .unwrap()
        });
        let want = ops::cpu::topk_small(&x, rows, n, k);
        assert_eq!(read_u32(&ids), want, "top_vocab n {n} k {k}");
        let wv: Vec<f32> = want
            .iter()
            .enumerate()
            .map(|(i, &id)| x[(i / k) * n + id as usize])
            .collect();
        assert_eq!(
            bits(&read(&vals)),
            bits(&wv),
            "top_vocab values n {n} k {k}"
        );
    }
}

#[test]
fn readout_edges_and_chain_are_the_twins() {
    for (name, facts) in both_targets() {
        for seed in [31u64, 32, 33, 34] {
            let mut t = tiny(facts.clone(), seed);
            let cfg = t.twin.cfg.clone();
            let tp = taps(&t.target, 0, 20, seed);
            for i in 0..20 {
                t.twin
                    .commit_taps(i as u64, &tp[i * cfg.tap_row()..(i + 1) * cfg.tap_row()]);
            }
            let root = (seed * 37 % 290) as u32;
            let tw = t.twin.draft(&t.target, root, 20, 7);
            // The GPU readout of the twin's own hidden rows: bytes everywhere.
            for m in [1usize, 4, 7] {
                let hv = upload(Elem::BF16, &tw.hidden);
                let bufs = ReadoutBufs::alloc(backend().as_ref(), &cfg, m).unwrap();
                run(|b| t.gpu.readout(b, &t.gtarget, &hv, root, &bufs).unwrap());
                let want = readout(&cfg, &t.twin.w, &t.target, &tw.hidden, m);
                assert_eq!(
                    read_u32(&bufs.cand),
                    want.cand,
                    "{name} seed {seed} m {m}: candidates"
                );
                assert_eq!(
                    bits(&read(&bufs.unary)),
                    bits(&want.unary),
                    "{name} {seed} {m}: unary"
                );
                same(
                    &read(&bufs.hp),
                    &want.hp,
                    &format!("{name} {seed} {m}: hidden projection"),
                );
                let edges = read(&bufs.edges);
                let k = want.k;
                for s in 0..m {
                    for p in 0..k {
                        let pred = if s == 0 {
                            root
                        } else {
                            want.cand[(s - 1) * k + p]
                        };
                        for c in 0..k {
                            let e = edge(
                                &t.twin.w,
                                pred,
                                &want.hp[s * cfg.selector_rank..(s + 1) * cfg.selector_rank],
                                want.cand[s * k + c],
                            );
                            assert_eq!(
                                edges[(s * k + p) * k + c].to_bits(),
                                e.to_bits(),
                                "{name} {seed} {m}: edge ({s},{p},{c})"
                            );
                        }
                    }
                }
                // The chain from the GPU's readout is the twin's best path, both ways the twin computes it.
                let got = dflash::path::walk(&want, &edges, facts.softcap);
                let tc = chain(&t.twin.w, &want, root, facts.softcap);
                assert_eq!(got, tc, "{name} {seed} {m}: chain");
                let lat = lattice(&t.twin.w, &want, root, facts.softcap);
                assert_eq!(
                    got.index,
                    follow(&lat, m, k),
                    "{name} {seed} {m}: best path"
                );
                // The cap is applied after the correction, on every score.
                if let Some(c) = facts.softcap {
                    for s in 0..m {
                        let p = if s == 0 { 0 } else { got.index[s - 1] };
                        for cc in 0..k {
                            let raw =
                                ops::cpu::fadd(want.unary[s * k + cc], edges[(s * k + p) * k + cc]);
                            assert_eq!(
                                got.scores[s * k + cc].to_bits(),
                                softcap(raw, c.cap).to_bits()
                            );
                        }
                    }
                }
            }
            // The whole round on the GPU: the same chain as the twin's round.
            let mut ring = t.gpu.new_ring().unwrap();
            gpu_append(&t.gpu, &mut ring, &tp, 20, 0);
            let gd = t.gpu.draft(&t.gtarget, &ring, root, 20, 7).unwrap();
            let (r, eq) = rel_rms(&gd.hidden, &tw.hidden);
            println!(
                "{name} seed {seed}: round hidden rel RMS {r:.2e} ({:.1}% byte-equal); chain {:?} twin {:?}",
                eq * 100.0,
                gd.chain.tokens,
                tw.chain.tokens
            );
            assert!(r <= BLOCK_BAR);
            assert_eq!(
                gd.chain.tokens, tw.chain.tokens,
                "{name} seed {seed}: round chain"
            );
        }
    }
}

#[test]
fn gpu_proposer_matches_the_twin_and_times_a_block() {
    let t = tiny(inkling_like_facts(), 41);
    let mut twin = t.twin.clone();
    let mut gp = GpuProposer::new(&t.gpu, &t.gtarget).unwrap();
    for p in 0..16u64 {
        let tp = t.target.taps(p);
        twin.commit(p, &tp);
        gp.commit(p, &tp);
    }
    for m in [0usize, 1, 3, 7, 9] {
        assert_eq!(
            gp.propose(&t.target, 5, 16, m),
            twin.propose(&t.target, 5, 16, m),
            "m {m}"
        );
    }
    // A first timing of one drafter block on the tiny target (a sanity figure, not a bar).
    let _ = t.gpu.draft(&t.gtarget, &gp.ring, 5, 16, 7).unwrap();
    let mut gpu = Vec::new();
    let mut wall = Vec::new();
    for _ in 0..20 {
        let d = t.gpu.draft(&t.gtarget, &gp.ring, 5, 16, 7).unwrap();
        gpu.push(d.gpu_seconds * 1e3);
        wall.push(d.wall_seconds * 1e3);
    }
    gpu.sort_by(f64::total_cmp);
    wall.sort_by(f64::total_cmp);
    println!(
        "tiny drafter round (block of 8, m 7): GPU median {:.3} ms, wall median {:.3} ms; launches {:?}",
        gpu[10],
        wall[10],
        t.gpu.kit.ops.take_launches().len()
    );
}
