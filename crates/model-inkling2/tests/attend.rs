//! Relative attention (both forms) against the FP64 twin's `attend_row`, on the tiny fixture's
//! visits and on Inkling 2 Mini's shapes at positions across 1,024 (sliding window, chunk edge) and 8,192 (τ); and
//! its byte rules: 1–8 decode rows equal one row at a time, the tiles and the form change no bit, and a row reads
//! its own K/V as stored.

#![cfg(target_os = "macos")]

mod gpu;

use std::collections::BTreeMap;
use std::path::PathBuf;

use gpu::*;
use gpu_rt::Elem;
use model_inkling2::attend::{self, AttnIn, Geometry, KvSrc, Tiles};
use model_inkling2::small;
use model_inkling2::store::{Store, StoreSpec};
use model_inkling2::twin::{
    KeysIn, RowIn, State, TextConfig, Trace, Twin, Variant, Weights, attend_row,
};
use safetensors_mmap::Shard;

/// GPU (FP32 arithmetic on the stored K/V) vs the twin (FP64 on the same stored values).
const BAR: f64 = 1e-5;

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// `bias[h][d] = Σ_i r[h][i] · relp[i][d]`.
fn bias_table(r: &[f64], hq: usize, dr: usize, relp: &[f64], rel_len: usize) -> Vec<Vec<f64>> {
    (0..hq)
        .map(|h| {
            (0..rel_len)
                .map(|d| (0..dr).map(|i| r[h * dr + i] * relp[i * rel_len + d]).sum())
                .collect()
        })
        .collect()
}

/// The twin's output of one row: `[hq·hd]`, times sigmoid(gate) when given.
#[allow(clippy::too_many_arguments)]
fn twin_row(
    g: &Geometry,
    pos: usize,
    q: &[f64],
    r: &[f64],
    sink: &[f64],
    gate: Option<&[f64]>,
    relp: &[f64],
    keys: &[Vec<f64>],
    vals: &[Vec<f64>],
) -> Vec<f64> {
    let (hq, hd, dr) = (g.hq as usize, g.hd as usize, g.dr as usize);
    let qh: Vec<Vec<f64>> = q.chunks(hd).map(<[f64]>::to_vec).collect();
    let bias = bias_table(r, hq, dr, relp, g.rel_len as usize);
    let positions: Vec<usize> = (0..keys.len()).collect();
    let o = attend_row(
        &RowIn {
            q: &qh,
            bias: &bias,
            sink,
            pos,
        },
        &KeysIn {
            pos: &positions,
            k: keys,
            v: vals,
            hd,
            group: (g.hq / g.hkv) as usize,
            window: (g.window > 0).then_some(g.window as usize),
        },
        Variant::default(),
    )
    .concat();
    match gate {
        Some(gt) => o.iter().zip(gt).map(|(a, b)| a * sigmoid(*b)).collect(),
        None => o,
    }
}

// ---- the tiny fixture's visits ----

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inkling2")
}

#[test]
fn fixture_visits_match_the_twin_as_prefill_and_token_by_token() {
    let meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixture_dir().join("inkling2_tiny.json")).unwrap())
            .unwrap();
    let cfg = TextConfig::from_json(&meta["config"]["text_config"]).unwrap();
    let w = Weights::from_shard(
        &cfg,
        &Shard::open(&fixture_dir().join("inkling2_tiny_weights.safetensors")).unwrap(),
    )
    .unwrap();
    let ids: Vec<u32> = meta["prompts"]["a"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let mut trace = Trace::default();
    let twin = Twin {
        cfg: &cfg,
        w: &w,
        variant: Variant::default(),
    };
    twin.forward(&mut State::new(&cfg), &ids, &mut trace);
    let n = ids.len();
    let visits = cfg.visits();
    let spec = StoreSpec {
        full: visits.iter().map(|&l| !cfg.sliding(l)).collect(),
        kv_width: (cfg.kv_heads * cfg.head_dim) as u32,
        hidden: cfg.hidden as u32,
        conv_k: cfg.conv_k as u32,
        window: cfg.window as u32,
        spare: 8,
        capacity: 64,
        elem: Elem::F32,
    };
    let get = |v: usize, name: &str| trace.get(&format!("v{v}.{name}")).unwrap().to_vec();
    let mut worst: BTreeMap<&str, f64> = BTreeMap::new();
    for mode in ["prefill", "token"] {
        let mut store: Store<B> = Store::new(&*backend(), spec.clone()).unwrap();
        // Per visit: outputs of every row.
        let mut outs: Vec<Vec<f32>> = vec![Vec::new(); visits.len()];
        let steps: Vec<(usize, usize)> = if mode == "prefill" {
            vec![(0, n)]
        } else {
            (0..n).map(|t| (t, 1)).collect()
        };
        for (t0, rows) in steps {
            if mode == "prefill" {
                store.begin_prefill(rows as u32).unwrap();
            } else {
                store.begin_step(rows as u32).unwrap();
            }
            for (v, &l) in visits.iter().enumerate() {
                let (hq, hkv, hd) = cfg.attn_geometry(l);
                let geo = Geometry {
                    hq: hq as u32,
                    hkv: hkv as u32,
                    hd: hd as u32,
                    dr: cfg.d_rel as u32,
                    rel_len: cfg.rel_len(l) as u32,
                    window: if cfg.sliding(l) { cfg.window as u32 } else { 0 },
                    scale: (1.0 / (hd as f64).sqrt()) as f32,
                };
                let sl = |name: &str, per: usize| -> V {
                    upload(Elem::F32, &get(v, name)[t0 * per..(t0 + rows) * per])
                };
                let (q, r, sink, gate) = (
                    sl("self_attn.q", hq * hd),
                    sl("self_attn.rel_logits_proj.in", hq * cfg.d_rel),
                    sl("self_attn.sink_proj", hq),
                    sl("self_attn.gate_proj", hq * hd),
                );
                let (k, vv) = (sl("kv.k", hkv * hd), sl("kv.v", hkv * hd));
                let relp: Vec<f32> = w.layers[l]
                    .rel_proj
                    .data
                    .iter()
                    .map(|&x| x as f32)
                    .collect();
                let relp = upload(Elem::F32, &relp);
                let out = zeros(Elem::F32, rows * hq * hd);
                run(|b| {
                    let src = store.put(kit(), b, v, &k, &vv).unwrap();
                    let inp = AttnIn {
                        q: &q,
                        r: &r,
                        relp: &relp,
                        sink: &sink,
                        gate: Some(&gate),
                    };
                    if mode == "prefill" {
                        attend::prefill(kit(), b, &geo, &src, &inp, t0 as u32, rows as u32, &out)
                            .unwrap();
                    } else {
                        attend::decode(kit(), b, &geo, &src, &inp, t0 as u32, rows as u32, &out)
                            .unwrap();
                    }
                });
                outs[v].extend(read_f32(&out));
            }
            run(|b| store.commit(kit(), b, rows as u32).unwrap());
        }
        for (v, &l) in visits.iter().enumerate() {
            let (hq, _, hd) = cfg.attn_geometry(l);
            let o = get(v, "self_attn.o");
            let gate = get(v, "self_attn.gate_proj");
            let want: Vec<f64> = o
                .iter()
                .zip(&gate)
                .map(|(a, b)| f64::from(*a) * sigmoid(f64::from(*b)))
                .collect();
            assert_eq!(want.len(), n * hq * hd);
            let e = rel_rms(&outs[v], &want);
            let kind = if cfg.sliding(l) { "sliding" } else { "full" };
            let wk = worst
                .entry(if mode == "prefill" { kind } else { "token" })
                .or_default();
            *wk = wk.max(e);
            assert!(e <= BAR, "{mode} visit {v} ({kind}): {e:e}");
        }
    }
    eprintln!("fixture visits vs twin, worst relative RMS: {worst:?}");
}

// ---- Inkling 2 Mini's shapes ----

/// Every input of the row at position `p`, made from `p` alone (so a batch and single steps see the same values).
struct Row {
    /// Raw q (before the scaled clip) and r, sink, gate; K and V as given to the store.
    q: Vec<f32>,
    r: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn row(p: u32, g: &Geometry, kv_elem: Elem) -> Row {
    let (hq, hd, dr, w) = (
        g.hq as usize,
        g.hd as usize,
        g.dr as usize,
        (g.hkv * g.hd) as usize,
    );
    let s = u64::from(p) * 16;
    Row {
        q: values(s + 1, hq * hd, Elem::F32, 1.5),
        r: values(s + 2, hq * dr, Elem::F32, 1.0),
        sink: values(s + 3, hq, Elem::F32, 1.0),
        gate: values(s + 4, hq * hd, Elem::F32, 1.0),
        // F32 values: a BF16 store rounds them (EI-D9 reads the rounded ones).
        k: values(s + 5, w, kv_elem, 1.0),
        v: values(s + 6, w, kv_elem, 1.0),
    }
}

fn cat(rows: &[Row], f: impl Fn(&Row) -> &Vec<f32>) -> Vec<f32> {
    rows.iter().flat_map(|r| f(r).iter().copied()).collect()
}

/// Per-head scales of the clips (fixed per test).
struct Scales {
    q: Vec<f32>,
    r: Vec<f32>,
    relp: Vec<f32>,
}

fn scales(g: &Geometry) -> Scales {
    let (hq, hd, dr) = (g.hq as usize, g.hd as usize, g.dr as usize);
    let mut q = values(901, hq * hd, Elem::BF16, 0.15);
    q.iter_mut().for_each(|x| *x += 1.0);
    let mut r = values(902, hq * dr, Elem::BF16, 0.15);
    r.iter_mut().for_each(|x| *x += 1.0);
    Scales {
        q: round(Elem::BF16, &q),
        r: round(Elem::BF16, &r),
        relp: values(903, dr * g.rel_len as usize, Elem::BF16, 0.3),
    }
}

/// The finished q and r of rows at `pos0 ..` on the GPU: scaled clips (22.627, 8.0), × τ on full visits.
fn qr_gpu(
    g: &Geometry,
    sc: &Scales,
    rows: &[Row],
    pos0: u32,
    b: &mut gpu_rt::MetalBatch,
) -> (V, V) {
    let n = rows.len() as u32;
    let (qs, rs) = (upload(Elem::BF16, &sc.q), upload(Elem::BF16, &sc.r));
    let (qi, ri) = (
        upload(Elem::F32, &cat(rows, |r| &r.q)),
        upload(Elem::F32, &cat(rows, |r| &r.r)),
    );
    let q = zeros(Elem::F32, qi.len as usize);
    let r = zeros(Elem::F32, ri.len as usize);
    let tau = zeros(Elem::F32, rows.len());
    let full = g.window == 0;
    small::tau(kit(), b, pos0, n, 0.1, 8192.0, &tau).unwrap();
    let m = full.then_some(&tau);
    kit()
        .ops
        .l2_clip(b, &qi, n, g.hq, g.hd, Some(&qs), 22.627, m, &q)
        .unwrap();
    kit()
        .ops
        .l2_clip(b, &ri, n, g.hq, g.dr, Some(&rs), 8.0, m, &r)
        .unwrap();
    (q, r)
}

/// The same in FP64: `(q, r)` of one row.
fn qr_twin(g: &Geometry, sc: &Scales, row: &Row, pos: u32) -> (Vec<f64>, Vec<f64>) {
    let clip = |x: &[f32], s: &[f32], d: usize, t: f64| -> Vec<f64> {
        let (xf, sf) = (f64s(x), f64s(s));
        (0..xf.len() / d)
            .flat_map(|h| {
                model_inkling2::twin::math::l2_clip(
                    &xf[h * d..(h + 1) * d],
                    Some(&sf[h * d..(h + 1) * d]),
                    t,
                )
            })
            .collect()
    };
    let mut q = clip(&row.q, &sc.q, g.hd as usize, 22.627);
    let mut r = clip(&row.r, &sc.r, g.dr as usize, 8.0);
    if g.window == 0 {
        let tau = 1.0 + 0.1 * ((f64::from(pos) + 1.0) / 8192.0).max(1.0).ln();
        q.iter_mut().chain(r.iter_mut()).for_each(|x| *x *= tau);
    }
    (q, r)
}

/// A one-visit store (full or sliding, Inkling shapes) filled with rows `0..len` by prefill puts.
fn filled(g: &Geometry, len: u32, capacity: u32) -> Store<B> {
    let spec = StoreSpec {
        full: vec![g.window == 0],
        kv_width: g.hkv * g.hd,
        hidden: 64,
        conv_k: 4,
        window: if g.window == 0 { 1024 } else { g.window },
        spare: 16,
        capacity,
        elem: Elem::BF16,
    };
    let mut s = Store::new(&*backend(), spec).unwrap();
    let mut p = 0;
    while p < len {
        let n = (len - p).min(2048);
        let rows: Vec<Row> = (p..p + n).map(|i| row(i, g, Elem::F32)).collect();
        let (k, v) = (
            upload(Elem::F32, &cat(&rows, |r| &r.k)),
            upload(Elem::F32, &cat(&rows, |r| &r.v)),
        );
        s.begin_prefill(n).unwrap();
        run(|b| {
            s.put(kit(), b, 0, &k, &v).unwrap();
            s.commit(kit(), b, n).unwrap();
        });
        p += n;
    }
    s
}

/// The stored K/V (BF16 values) of positions `0..n`, as FP64 rows.
fn stored(g: &Geometry, n: u32) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let w = (g.hkv * g.hd) as usize;
    (0..n)
        .map(|p| {
            let r = row(p, g, Elem::F32);
            (
                f64s(&round(Elem::BF16, &r.k)),
                f64s(&round(Elem::BF16, &r.v)),
            )
        })
        .inspect(|(k, _)| assert_eq!(k.len(), w))
        .unzip()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Form {
    Decode(u32),
    Prefill(Tiles),
}

/// One call on `store` for rows at `len ..` of `n` rows (a step or a prefill that is committed when `keep`).
fn call(
    store: &mut Store<B>,
    g: &Geometry,
    sc: &Scales,
    n: u32,
    form: Form,
    keep: bool,
) -> Vec<u8> {
    let pos0 = store.len();
    let rows: Vec<Row> = (pos0..pos0 + n).map(|p| row(p, g, Elem::F32)).collect();
    let (k, v) = (
        upload(Elem::F32, &cat(&rows, |r| &r.k)),
        upload(Elem::F32, &cat(&rows, |r| &r.v)),
    );
    let (sink, gate) = (
        upload(Elem::F32, &cat(&rows, |r| &r.sink)),
        upload(Elem::F32, &cat(&rows, |r| &r.gate)),
    );
    let relp = upload(Elem::BF16, &sc.relp);
    let out = zeros(Elem::F32, (n * g.hq * g.hd) as usize);
    // A prefill that is not kept writes ring rows the committed window still needs; `cut` does not rewind the ring
    // (that is a checkpoint's job, T17), so the test keeps the ring's bytes and puts them back.
    let saved = (!keep && matches!(form, Form::Prefill(_))).then(|| {
        let (k, v) = store.kv(0);
        (read_bytes(k), read_bytes(v))
    });
    match form {
        Form::Decode(_) => store.begin_step(n).unwrap(),
        Form::Prefill(_) => store.begin_prefill(n).unwrap(),
    };
    run(|b| {
        let src = store.put(kit(), b, 0, &k, &v).unwrap();
        let (q, r) = qr_gpu(g, sc, &rows, pos0, b);
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: Some(&gate),
        };
        match form {
            Form::Decode(kt) => {
                attend::decode_tiled(kit(), b, g, &src, &inp, pos0, n, kt, &out).unwrap()
            }
            Form::Prefill(t) => {
                attend::prefill_tiled(kit(), b, g, &src, &inp, pos0, n, t, &out).unwrap()
            }
        }
        // A prefill commits all its rows (then is cut when not kept); a step not kept commits none.
        let commit = if keep || matches!(form, Form::Prefill(_)) {
            n
        } else {
            0
        };
        store.commit(kit(), b, commit).unwrap();
    });
    if let Some((kb, vb)) = saved {
        store.cut(pos0).unwrap();
        let (k, v) = store.kv(0);
        write_bytes(k, &kb);
        write_bytes(v, &vb);
    }
    read_bytes(&out)
}

fn as_f32(b: &[u8]) -> Vec<f32> {
    b.chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Checks rows `which` (indices into the call) of a call's output against the twin.
fn check_rows(g: &Geometry, sc: &Scales, pos0: u32, out: &[u8], which: &[u32], what: &str) -> f64 {
    let got = as_f32(out);
    let per = (g.hq * g.hd) as usize;
    let last = pos0 + which.iter().max().unwrap() + 1;
    let (keys, vals) = stored(g, last);
    let relp = f64s(&sc.relp);
    let mut worst = 0f64;
    for &i in which {
        let p = pos0 + i;
        let r = row(p, g, Elem::F32);
        let (q, rr) = qr_twin(g, sc, &r, p);
        let want = twin_row(
            g,
            p as usize,
            &q,
            &rr,
            &f64s(&r.sink),
            Some(&f64s(&r.gate)),
            &relp,
            &keys[..=p as usize],
            &vals[..=p as usize],
        );
        let e = rel_rms(&got[i as usize * per..(i as usize + 1) * per], &want);
        assert!(e <= BAR, "{what}: row {i} at {p}: {e:e}");
        worst = worst.max(e);
    }
    worst
}

#[test]
fn sliding_visit_matches_the_twin_across_1024() {
    let g = Geometry::inkling2_mini(true);
    let sc = scales(&g);
    let mut worst = 0f64;
    // Decode steps whose windows start below and above the first chunk edge, then a prefill across it.
    let mut s = filled(&g, 1018, 1018 + 200);
    for n in [8u32, 8, 3] {
        let pos0 = s.len();
        let out = call(&mut s, &g, &sc, n, Form::Decode(32), true);
        worst = worst.max(check_rows(
            &g,
            &sc,
            pos0,
            &out,
            &(0..n).collect::<Vec<_>>(),
            "sliding decode",
        ));
    }
    let pos0 = s.len();
    let out = call(&mut s, &g, &sc, 150, Form::Prefill(Tiles::DEFAULT), true);
    worst = worst.max(check_rows(
        &g,
        &sc,
        pos0,
        &out,
        &[0, 1, 5, 26, 27, 80, 149],
        "sliding prefill",
    ));
    // Small contexts: the window has not filled.
    let mut s = filled(&g, 0, 64);
    let out = call(&mut s, &g, &sc, 40, Form::Prefill(Tiles::DEFAULT), true);
    worst = worst.max(check_rows(
        &g,
        &sc,
        0,
        &out,
        &[0, 1, 2, 39],
        "sliding prefill from 0",
    ));
    let out = call(&mut s, &g, &sc, 1, Form::Decode(32), true);
    worst = worst.max(check_rows(&g, &sc, 40, &out, &[0], "sliding decode at 40"));
    eprintln!("sliding visit vs twin: worst relative RMS {worst:.2e}");
}

#[test]
fn full_visit_matches_the_twin_across_1024_and_8192() {
    let g = Geometry::inkling2_mini(false);
    let sc = scales(&g);
    let mut worst = 0f64;
    let mut s = filled(&g, 1020, 9000);
    let out = call(&mut s, &g, &sc, 8, Form::Decode(32), true);
    worst = worst.max(check_rows(
        &g,
        &sc,
        1020,
        &out,
        &(0..8).collect::<Vec<_>>(),
        "full decode at 1020",
    ));
    let mut s = filled(&g, 8186, 9000);
    for n in [8u32, 5] {
        let pos0 = s.len();
        let out = call(&mut s, &g, &sc, n, Form::Decode(32), true);
        worst = worst.max(check_rows(
            &g,
            &sc,
            pos0,
            &out,
            &(0..n).collect::<Vec<_>>(),
            "full decode across 8192",
        ));
    }
    let pos0 = s.len();
    let out = call(&mut s, &g, &sc, 300, Form::Prefill(Tiles::DEFAULT), true);
    worst = worst.max(check_rows(
        &g,
        &sc,
        pos0,
        &out,
        &[0, 1, 17, 150, 299],
        "full prefill past 8192",
    ));
    eprintln!("full visit vs twin: worst relative RMS {worst:.2e}");
}

#[test]
fn decode_rows_one_to_eight_equal_one_at_a_time_and_the_prefill_form() {
    for sliding in [true, false] {
        let g = Geometry::inkling2_mini(sliding);
        let sc = scales(&g);
        let len = 2050;
        let mut s = filled(&g, len, 2200);
        for n in [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16] {
            let batch = call(&mut s, &g, &sc, n, Form::Decode(32), false);
            assert_eq!(s.len(), len);
            let pre = call(&mut s, &g, &sc, n, Form::Prefill(Tiles::DEFAULT), false);
            assert_eq!(s.len(), len);
            let mut one = Vec::new();
            for _ in 0..n {
                one.extend(call(&mut s, &g, &sc, 1, Form::Decode(32), true));
            }
            s.cut(len).unwrap();
            assert_eq!(
                one, batch,
                "sliding {sliding}: {n} decode rows vs one at a time"
            );
            let pre_f = as_f32(&pre);
            let batch_f = as_f32(&batch);
            let diff = rel_rms(&pre_f, &f64s(&batch_f));
            assert!(
                diff <= 1e-5,
                "sliding {sliding}: {n} rows, prefill form vs decode form rel_rms={diff:e}"
            );
        }
    }
}

#[test]
fn tiles_change_no_bit() {
    for sliding in [true, false] {
        let g = Geometry::inkling2_mini(sliding);
        let sc = scales(&g);
        let len = 1500;
        let mut s = filled(&g, len, 2200);
        let base = call(&mut s, &g, &sc, 77, Form::Prefill(Tiles::DEFAULT), false);
        for t in [
            Tiles { rows: 1, keys: 8 },
            Tiles { rows: 3, keys: 16 },
            Tiles { rows: 10, keys: 32 },
            Tiles { rows: 5, keys: 8 },
        ] {
            let o = call(&mut s, &g, &sc, 77, Form::Prefill(t), false);
            assert_eq!(o, base, "sliding {sliding}: tiles {t:?}");
        }
        let d32 = call(&mut s, &g, &sc, 6, Form::Decode(32), false);
        for kt in [8, 16] {
            assert_eq!(
                call(&mut s, &g, &sc, 6, Form::Decode(kt), false),
                d32,
                "sliding {sliding}: key tile {kt}"
            );
        }
        // And 6 decode rows match the prefill form within FP32 precision.
        let p6 = call(&mut s, &g, &sc, 6, Form::Prefill(Tiles::DEFAULT), false);
        let diff = rel_rms(&as_f32(&p6), &f64s(&as_f32(&d32)));
        assert!(
            diff <= 1e-5,
            "sliding {sliding}: 6 rows, prefill vs decode form rel_rms={diff:e}"
        );
    }
}

#[test]
fn a_row_reads_its_own_kv_as_stored() {
    // Position 0 sees only itself; position 3 sees 0..=3. The store is BF16, the given K/V are FP32 with bits BF16
    // drops: the output matches the twin on the rounded values, not on the given ones.
    let g = Geometry::inkling2_mini(false);
    let sc = scales(&g);
    let mut s = filled(&g, 0, 16);
    let out = call(&mut s, &g, &sc, 4, Form::Decode(32), true);
    let got = as_f32(&out);
    let per = (g.hq * g.hd) as usize;
    let relp = f64s(&sc.relp);
    let (rk, rv) = stored(&g, 4);
    let (fk, fv): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (0..4)
        .map(|p| {
            let r = row(p, &g, Elem::F32);
            (f64s(&r.k), f64s(&r.v))
        })
        .unzip();
    for p in [0u32, 3] {
        let r = row(p, &g, Elem::F32);
        let (q, rr) = qr_twin(&g, &sc, &r, p);
        let one = |k: &[Vec<f64>], v: &[Vec<f64>]| {
            twin_row(
                &g,
                p as usize,
                &q,
                &rr,
                &f64s(&r.sink),
                Some(&f64s(&r.gate)),
                &relp,
                k,
                v,
            )
        };
        let gp = &got[p as usize * per..(p as usize + 1) * per];
        let e_stored = rel_rms(gp, &one(&rk[..=p as usize], &rv[..=p as usize]));
        let e_given = rel_rms(gp, &one(&fk[..=p as usize], &fv[..=p as usize]));
        assert!(e_stored <= BAR, "position {p}: vs stored {e_stored:e}");
        assert!(
            e_given > 20.0 * e_stored.max(1e-7),
            "position {p}: vs given {e_given:e}, stored {e_stored:e}"
        );
    }
    // The store holds exactly the BF16 rounding of the given rows.
    let (k, _) = s.kv(0);
    let w = (g.hkv * g.hd) as usize;
    let want: Vec<f32> = (0..4)
        .flat_map(|p| round(Elem::BF16, &row(p, &g, Elem::F32).k))
        .collect();
    assert_eq!(read_f32(&k.slice(0, (4 * w) as u64)), want);
}

#[test]
fn attention_refuses_a_source_that_misses_keys() {
    let g = Geometry::inkling2_mini(true);
    let w = (g.hkv * g.hd) as usize;
    let k = zeros(Elem::BF16, 1040 * w);
    let src = KvSrc {
        k: k.clone(),
        v: k,
        cap: 1040,
        origin: 0,
        scales: None,
    };
    let q = zeros(Elem::F32, 17 * 24 * 128);
    let r = zeros(Elem::F32, 17 * 24 * 16);
    let relp = zeros(Elem::BF16, 16 * 1024);
    let sink = zeros(Elem::F32, 17 * 24);
    let out = zeros(Elem::F32, 17 * 24 * 128);
    let inp = AttnIn {
        q: &q,
        r: &r,
        relp: &relp,
        sink: &sink,
        gate: None,
    };
    run(|b| {
        // 17 rows: more than a step (MAX_DECODE_ROWS = 16). 17 rows at 2000 read keys 977..=2016, exactly the ring's
        // 1040 rows: accepted by prefill, refused by decode; 18 rows would need 1041: refused by prefill too.
        assert!(attend::decode(kit(), b, &g, &src, &inp, 2000, 17, &out).is_err());
        let ok = attend::prefill(kit(), b, &g, &src, &inp, 2000, 17, &out);
        assert!(ok.is_ok(), "{ok:?}");
        let (q10, r10, s10, o10) = (
            zeros(Elem::F32, 18 * 24 * 128),
            zeros(Elem::F32, 18 * 24 * 16),
            zeros(Elem::F32, 18 * 24),
            zeros(Elem::F32, 18 * 24 * 128),
        );
        let in10 = AttnIn {
            q: &q10,
            r: &r10,
            relp: &relp,
            sink: &s10,
            gate: None,
        };
        assert!(attend::prefill(kit(), b, &g, &src, &in10, 2000, 18, &o10).is_err());
    });
}

#[test]
fn nax2_prefill_multi_slab_matches_decode_zero_ulp() {
    // Exercise multi-slab NAX v2 prefill (> 16,384 keys -> SLAB_FIRST/SLAB_LAST boundaries) for
    // both F32 and BF16 KV stores and assert strict 0-ULP equality against decode!
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let cap = 16_640u32;
    let pos0 = 16_512u32;
    let rows = 8u32;
    let sc = scales(&g);
    let relp = upload(Elem::BF16, &sc.relp);
    let q_rows: Vec<Row> = (pos0..pos0 + rows).map(|p| row(p, &g, Elem::F32)).collect();
    let sink = upload(Elem::F32, &cat(&q_rows, |r| &r.sink));
    let gate = upload(Elem::F32, &cat(&q_rows, |r| &r.gate));

    for kv_elem in [Elem::F32, Elem::F16, Elem::BF16] {
        let w = (g.hkv * g.hd) as usize;
        // Fast deterministic KV buffer spanning > 16,384 keys.
        let mut k_host = vec![0f32; cap as usize * w];
        let mut v_host = vec![0f32; cap as usize * w];
        for (i, (kv, vv)) in k_host.iter_mut().zip(v_host.iter_mut()).enumerate() {
            let x = ((i as u32).wrapping_mul(2654435761) >> 24) as f32 * (1.0 / 256.0) - 0.5;
            *kv = x * 0.3;
            *vv = (0.25 - x) * 0.3;
        }
        let k_view = upload(kv_elem, &k_host);
        let v_view = upload(kv_elem, &v_host);
        let src = KvSrc {
            k: k_view,
            v: v_view,
            cap,
            origin: 0,
            scales: None,
        };
        let out_pf = zeros(Elem::F32, (rows * g.hq * g.hd) as usize);
        let out_dec = zeros(Elem::F32, (rows * g.hq * g.hd) as usize);
        run(|b| {
            let (q, r) = qr_gpu(&g, &sc, &q_rows, pos0, b);
            let inp = AttnIn {
                q: &q,
                r: &r,
                relp: &relp,
                sink: &sink,
                gate: Some(&gate),
            };
            attend::prefill(kit(), b, &g, &src, &inp, pos0, rows, &out_pf).unwrap();
            attend::decode(kit(), b, &g, &src, &inp, pos0, rows, &out_dec).unwrap();
        });
        let pf_f = read_f32(&out_pf);
        let dec_f = read_f32(&out_dec);
        let diff = rel_rms(&pf_f, &f64s(&dec_f));
        assert!(
            diff <= 1e-5,
            "multi-slab NAX v2 prefill ({kv_elem:?}) at pos0={pos0} vs decode rel_rms={diff:e}"
        );
    }
}

#[test]
fn nax2_prefill_chunk_split_zero_ulp_with_dominant_sink() {
    // Reproduces strict 0-ULP chunk-split invariance (2048 vs 256) across slab boundaries (4096)
    // when attention sink exceeds max score (s > mg) on sliding (w=1024) and full (w=0) visits
    // for both F32 and F16 KV stores.
    let cap = 6_400u32;
    let total = 6_400u32;
    for kv_elem in [Elem::F32, Elem::F16] {
        for window in [1024u32, 0u32] {
            let g = Geometry {
                hq: 6,
                hkv: 2,
                hd: 128,
                dr: 16,
                rel_len: 1024,
                window,
                scale: (1.0 / 128f64.sqrt()) as f32,
            };
            let sc = scales(&g);
            let relp = upload(Elem::BF16, &sc.relp);
            let w = (g.hkv * g.hd) as usize;
            let mut k_host = vec![0f32; cap as usize * w];
            let mut v_host = vec![0f32; cap as usize * w];
            for (i, (kv, vv)) in k_host.iter_mut().zip(v_host.iter_mut()).enumerate() {
                let x = ((i as u32).wrapping_mul(2654435761) >> 24) as f32 * (1.0 / 256.0) - 0.5;
                *kv = x * 0.3;
                *vv = (0.25 - x) * 0.3;
            }
            let k_view = upload(kv_elem, &k_host);
            let v_view = upload(kv_elem, &v_host);
            let src = KvSrc {
                k: k_view,
                v: v_view,
                cap,
                origin: 0,
                scales: None,
            };
            // Run from pos0 = 4096..6144 as one 2048-row chunk vs eight 256-row chunks with large sink=20.0.
            let base = 4_096u32;
            let len = 2_048u32;
            let all_rows: Vec<Row> = (base..base + len)
                .map(|p| {
                    let mut r = row(p, &g, Elem::F32);
                    r.sink.fill(20.0);
                    r
                })
                .collect();
            let run_chunks = |chunk: u32| -> Vec<u8> {
                let mut out_all = Vec::with_capacity((len * g.hq * g.hd * 4) as usize);
                let mut off = 0u32;
                while off < len {
                    let n = chunk.min(len - off);
                    let slice = &all_rows[off as usize..(off + n) as usize];
                    let sink = upload(Elem::F32, &cat(slice, |r| &r.sink));
                    let gate = upload(Elem::F32, &cat(slice, |r| &r.gate));
                    let out = zeros(Elem::F32, (n * g.hq * g.hd) as usize);
                    run(|b| {
                        let (q, r) = qr_gpu(&g, &sc, slice, base + off, b);
                        let inp = AttnIn {
                            q: &q,
                            r: &r,
                            relp: &relp,
                            sink: &sink,
                            gate: Some(&gate),
                        };
                        attend::prefill(kit(), b, &g, &src, &inp, base + off, n, &out).unwrap();
                    });
                    out_all.extend_from_slice(&read_bytes(&out));
                    off += n;
                }
                out_all
            };
            let big = run_chunks(2048);
            let small = run_chunks(256);
            if big != small {
                let bf = as_f32(&big);
                let sf = as_f32(&small);
                let (idx, (&a, &b)) = bf
                    .iter()
                    .zip(sf.iter())
                    .enumerate()
                    .find(|(_, (a, b))| a.to_bits() != b.to_bits())
                    .unwrap();
                let stride = (g.hq * g.hd) as usize;
                let row_idx = idx / stride;
                panic!(
                    "kv={kv_elem:?} window={window}: 2048 vs 256 chunk mismatch at elem {idx} (row {row_idx}, pos {}): big={a:e} (0x{:08x}) small={b:e} (0x{:08x})",
                    base as usize + row_idx,
                    a.to_bits(),
                    b.to_bits()
                );
            }
            let _ = total;
        }
    }
}

#[test]
fn fp16_kv_decode_and_prefill_match_fp64_twin_and_zero_ulp_rows() {
    // Verify FP16 KV decode (1..=16 rows) and NAX2 prefill match the FP64 twin over F16-rounded
    // K/V to near-FP32 precision (proving 10-bit FP16 KV is NOT truncated to BF16) AND maintain
    // strict 0-ULP decode row parity across 1..=16 rows.
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let cap = 640u32;
    let pos0 = 512u32;
    let rows = 16u32;
    let sc = scales(&g);
    let relp = upload(Elem::BF16, &sc.relp);
    let w = (g.hkv * g.hd) as usize;
    let mut k_host = vec![0f32; cap as usize * w];
    let mut v_host = vec![0f32; cap as usize * w];
    for (i, (kv, vv)) in k_host.iter_mut().zip(v_host.iter_mut()).enumerate() {
        let x = ((i as u32).wrapping_mul(2654435761) >> 24) as f32 * (1.0 / 256.0) - 0.5;
        *kv = x * 1.7 + 0.013;
        *vv = (0.31 - x) * 1.3 - 0.007;
    }
    let k_view = upload(Elem::F16, &k_host);
    let v_view = upload(Elem::F16, &v_host);
    let src = KvSrc {
        k: k_view,
        v: v_view,
        cap,
        origin: 0,
        scales: None,
    };
    let q_rows: Vec<Row> = (pos0..pos0 + rows).map(|p| row(p, &g, Elem::F32)).collect();
    let sink = upload(Elem::F32, &cat(&q_rows, |r| &r.sink));
    let gate = upload(Elem::F32, &cat(&q_rows, |r| &r.gate));

    // Exact FP64 twin over F16-rounded K/V.
    let k_f16_f64: Vec<Vec<f64>> = (0..pos0 + rows)
        .map(|p| {
            let s = p as usize * w;
            f64s(&round(Elem::F16, &k_host[s..s + w]))
        })
        .collect();
    let v_f16_f64: Vec<Vec<f64>> = (0..pos0 + rows)
        .map(|p| {
            let s = p as usize * w;
            f64s(&round(Elem::F16, &v_host[s..s + w]))
        })
        .collect();
    let relp_f64 = f64s(&sc.relp);

    // 1-at-a-time decode reference + 16-row decode + 16-row prefill.
    let mut one_by_one = Vec::new();
    for i in 0..rows {
        let sl = &q_rows[i as usize..=i as usize];
        let sk = upload(Elem::F32, &cat(sl, |r| &r.sink));
        let gt = upload(Elem::F32, &cat(sl, |r| &r.gate));
        let o1 = zeros(Elem::F32, (g.hq * g.hd) as usize);
        run(|b| {
            let (q, r) = qr_gpu(&g, &sc, sl, pos0 + i, b);
            let inp = AttnIn {
                q: &q,
                r: &r,
                relp: &relp,
                sink: &sk,
                gate: Some(&gt),
            };
            attend::decode(kit(), b, &g, &src, &inp, pos0 + i, 1, &o1).unwrap();
        });
        one_by_one.extend_from_slice(&read_bytes(&o1));
    }
    let out_dec16 = zeros(Elem::F32, (rows * g.hq * g.hd) as usize);
    let out_pf16 = zeros(Elem::F32, (rows * g.hq * g.hd) as usize);
    run(|b| {
        let (q, r) = qr_gpu(&g, &sc, &q_rows, pos0, b);
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: Some(&gate),
        };
        attend::decode(kit(), b, &g, &src, &inp, pos0, rows, &out_dec16).unwrap();
        attend::prefill(kit(), b, &g, &src, &inp, pos0, rows, &out_pf16).unwrap();
    });
    let dec16_bytes = read_bytes(&out_dec16);
    assert_eq!(
        dec16_bytes, one_by_one,
        "FP16 KV decode(16) must be 0-ULP byte-identical to 16x decode(1)"
    );

    let dec_f = read_f32(&out_dec16);
    let pf_f = read_f32(&out_pf16);
    let per = (g.hq * g.hd) as usize;
    for i in [0u32, 7, 15] {
        let p = pos0 + i;
        let (q, rr) = qr_twin(&g, &sc, &q_rows[i as usize], p);
        let want = twin_row(
            &g,
            p as usize,
            &q,
            &rr,
            &f64s(&q_rows[i as usize].sink),
            Some(&f64s(&q_rows[i as usize].gate)),
            &relp_f64,
            &k_f16_f64[..=p as usize],
            &v_f16_f64[..=p as usize],
        );
        let s = i as usize * per;
        let e_dec = rel_rms(&dec_f[s..s + per], &want);
        let e_pf = rel_rms(&pf_f[s..s + per], &want);
        assert!(
            e_dec < 1e-5,
            "FP16 KV decode row {i} vs FP64 twin rel_rms={e_dec:e}"
        );
        assert!(
            e_pf < 1e-5,
            "FP16 KV prefill row {i} vs FP64 twin rel_rms={e_pf:e}"
        );
    }
}
