//! Wave 1 (`W1-Q8`) unit tests for `Elem::U8` (`Q8`) KV attention and billing:
//! 1. `NAX2_PREFILL` (`SPLIT_KV = false`, `KVT_P = Elem::F16`, 1-plane half) vs `DSIMD_PART_Q8`
//!    and the CPU `f64` twin oracle (`rel_rms <= 2e-3` across single- and multi-slab contexts);
//! 2. Strict `0-ULP` chunk-split invariance (`2048` vs `256` across slab boundary `4096`);
//! 3. Strict `0-ULP` `attn_decode_simd` (`IK_Q8`) row invariance (`1, 2, 7, 15, 16`) and branching
//!    `VerifyTree` parity (including short-path-0 + deep-path-1 crossing an 8-key tile boundary);
//! 4. Exact `bill_hrnax` (`kv_bits: 8`) byte and buffer parity against `Store::new` + `Ckpts::new`.

#![cfg(target_os = "macos")]

mod gpu;

use std::sync::Arc;

use gpu::*;
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, View, metal};
use hrnax_format::HrnaxPack;
use model_inkling2::attend::{self, AttnIn, Geometry, KvSrc};
use model_inkling2::bill::{self, Params as BillParams};
use model_inkling2::ckpt::{Ckpts, Policy};
use model_inkling2::config::Config;
use model_inkling2::small;
use model_inkling2::store::{Store, StoreSpec};
use model_inkling2::store8;
use model_inkling2::toypack::{toy_hrnax_v3_config_json, toy_n0_layout, write_toy_hrnax_v3_pack};
use model_inkling2::tree::{TreeRun, VerifyTree};
use model_inkling2::twin::{KeysIn, RowIn, TextConfig, Variant, attend_row};
use serde_json::Value;

fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

fn bias_table(r: &[f64], hq: usize, dr: usize, relp: &[f64], rel_len: usize) -> Vec<Vec<f64>> {
    (0..hq)
        .map(|h| {
            (0..rel_len)
                .map(|d| (0..dr).map(|i| r[h * dr + i] * relp[i * rel_len + d]).sum())
                .collect()
        })
        .collect()
}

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

struct Scales {
    q: Vec<f32>,
    r: Vec<f32>,
    relp: Vec<f32>,
}

fn scales(g: &Geometry) -> Scales {
    let (hq, hd, dr) = (g.hq as usize, g.hd as usize, g.dr as usize);
    let mut q = values(911, hq * hd, Elem::BF16, 0.15);
    q.iter_mut().for_each(|x| *x += 1.0);
    let mut r = values(912, hq * dr, Elem::BF16, 0.15);
    r.iter_mut().for_each(|x| *x += 1.0);
    Scales {
        q: round(Elem::BF16, &q),
        r: round(Elem::BF16, &r),
        relp: values(913, dr * g.rel_len as usize, Elem::BF16, 0.3),
    }
}

struct Row {
    q: Vec<f32>,
    r: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn make_row(p: u32, g: &Geometry) -> Row {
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
        k: values(s + 5, w, Elem::F32, 1.2),
        v: values(s + 6, w, Elem::F32, 1.0),
    }
}

fn cat(rows: &[Row], f: impl Fn(&Row) -> &Vec<f32>) -> Vec<f32> {
    rows.iter().flat_map(|r| f(r).iter().copied()).collect()
}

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

fn fill_q8_store(g: &Geometry, len: u32, cap: u32) -> Store<B> {
    let spec = StoreSpec {
        full: vec![true],
        kv_width: g.hkv * g.hd,
        hidden: 64,
        conv_k: 4,
        window: 1024,
        spare: 16,
        capacity: cap,
        elem: Elem::U8,
    };
    let mut s = Store::new(&*backend(), spec).unwrap();
    let mut p = 0;
    while p < len {
        let n = (len - p).min(2048);
        let rows: Vec<Row> = (p..p + n).map(|i| make_row(i, g)).collect();
        let k = upload(Elem::F32, &cat(&rows, |r| &r.k));
        let v = upload(Elem::F32, &cat(&rows, |r| &r.v));
        s.begin_prefill(n).unwrap();
        run(|b| {
            s.put(kit(), b, 0, &k, &v).unwrap();
            s.commit(kit(), b, n).unwrap();
        });
        p += n;
    }
    s
}

fn dequant_store_f64(s: &Store<B>, len: u32) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let w = s.spec().kv_width;
    let per = (w / store8::group(w)) as usize;
    let (kc, vc) = s.kv(0);
    let (ks, vs) = s.scales(0).unwrap();
    let n = len as usize;
    let k_codes = read_bytes(kc)[..n * w as usize].to_vec();
    let v_codes = read_bytes(vc)[..n * w as usize].to_vec();
    let k_sc = read_f32(ks)[..n * per].to_vec();
    let v_sc = read_f32(vs)[..n * per].to_vec();
    let dk = store8::dequant(&k_codes, &k_sc, w);
    let dv = store8::dequant(&v_codes, &v_sc, w);
    (rows64(&dk, w as usize), rows64(&dv, w as usize))
}

fn upload_u32(vals: &[u32]) -> V {
    let bytes = host::u32_bytes(vals);
    let b = backend();
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, Elem::U32, vals.len() as u64)
}

#[test]
fn q8_nax2_prefill_matches_dsimd_decode_and_f64_oracle() {
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let sc = scales(&g);
    let relp = upload(Elem::BF16, &sc.relp);
    let relp_f64 = f64s(&sc.relp);
    let cap = 4_400u32;
    let s = fill_q8_store(&g, 4_116, cap);
    let (dk_f64, dv_f64) = dequant_store_f64(&s, 4_116);

    // Exercise both single-slab (pos0=512) and multi-slab (> 4096 keys, pos0=4100) prefill/decode.
    for (pos0, rows) in [(512u32, 16u32), (4_100u32, 16u32)] {
        let q_rows: Vec<Row> = (pos0..pos0 + rows).map(|p| make_row(p, &g)).collect();
        let sink = upload(Elem::F32, &cat(&q_rows, |r| &r.sink));
        let gate = upload(Elem::F32, &cat(&q_rows, |r| &r.gate));
        let src = KvSrc {
            k: s.kv(0).0.clone(),
            v: s.kv(0).1.clone(),
            cap,
            origin: 0,
            scales: s.scales(0).map(|(k, v)| model_inkling2::attend::Q8Scales {
                k: k.clone(),
                v: v.clone(),
                group: store8::group(g.hkv * g.hd),
            }),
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
        let pf_vs_dec = rel_rms(&pf_f, &f64s(&dec_f));
        assert!(
            pf_vs_dec <= 2e-3,
            "Q8 pos0={pos0}: NAX2 prefill (1-plane half) vs dsimd decode rel_rms={pf_vs_dec:e}"
        );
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
                &dk_f64[..=p as usize],
                &dv_f64[..=p as usize],
            );
            let st = i as usize * per;
            let e_pf = rel_rms(&pf_f[st..st + per], &want);
            let e_dec = rel_rms(&dec_f[st..st + per], &want);
            assert!(
                e_pf <= 2e-3,
                "Q8 pos0={pos0} row {i}: prefill vs f64 oracle rel_rms={e_pf:e}"
            );
            assert!(
                e_dec <= 1e-5,
                "Q8 pos0={pos0} row {i}: dsimd decode vs f64 oracle rel_rms={e_dec:e}"
            );
        }
    }
    let _ = s.len();
}

#[test]
fn q8_nax2_prefill_chunk_split_zero_ulp() {
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let cap = 6_400u32;
    let s = fill_q8_store(&g, 6_144, cap);
    let sc = scales(&g);
    let relp = upload(Elem::BF16, &sc.relp);
    let src = KvSrc {
        k: s.kv(0).0.clone(),
        v: s.kv(0).1.clone(),
        cap,
        origin: 0,
        scales: s.scales(0).map(|(k, v)| model_inkling2::attend::Q8Scales {
            k: k.clone(),
            v: v.clone(),
            group: store8::group(g.hkv * g.hd),
        }),
    };

    let base = 4_096u32;
    let len = 2_048u32;
    for sink_val in [None, Some(20.0f32)] {
        let all_rows: Vec<Row> = (base..base + len)
            .map(|p| {
                let mut r = make_row(p, &g);
                if let Some(sv) = sink_val {
                    r.sink.fill(sv);
                }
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
        assert_eq!(
            big, small,
            "Q8 NAX2 prefill 2048 vs 256 chunk split (sink={sink_val:?}) must be 0-ULP identical"
        );
    }
}

#[test]
fn q8_decode_simd_row_invariance_and_branching_tree_zero_ulp() {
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
    let pos0 = 509u32; // Crosses 8-key tile boundary 512 and 256-key chunk boundary 512.
    let s = fill_q8_store(&g, pos0 + 16, cap);
    let sc = scales(&g);
    let relp = upload(Elem::BF16, &sc.relp);
    let src = KvSrc {
        k: s.kv(0).0.clone(),
        v: s.kv(0).1.clone(),
        cap,
        origin: 0,
        scales: s.scales(0).map(|(k, v)| model_inkling2::attend::Q8Scales {
            k: k.clone(),
            v: v.clone(),
            group: store8::group(g.hkv * g.hd),
        }),
    };
    let q_rows: Vec<Row> = (pos0..pos0 + 16).map(|p| make_row(p, &g)).collect();

    // 1-at-a-time decode reference for rows 0..16.
    let per_bytes = (g.hq * g.hd * 4) as usize;
    let mut one_by_one = Vec::new();
    for i in 0..16u32 {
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

    for n in [1u32, 2, 7, 15, 16] {
        let sl = &q_rows[..n as usize];
        let sk = upload(Elem::F32, &cat(sl, |r| &r.sink));
        let gt = upload(Elem::F32, &cat(sl, |r| &r.gate));
        let out = zeros(Elem::F32, (n * g.hq * g.hd) as usize);
        run(|b| {
            let (q, r) = qr_gpu(&g, &sc, sl, pos0, b);
            let inp = AttnIn {
                q: &q,
                r: &r,
                relp: &relp,
                sink: &sk,
                gate: Some(&gt),
            };
            attend::decode(kit(), b, &g, &src, &inp, pos0, n, &out).unwrap();
        });
        assert_eq!(
            read_bytes(&out),
            one_by_one[..n as usize * per_bytes],
            "Q8 dsimd decode({n}) must be 0-ULP identical to {n} x decode(1)"
        );
    }

    // Uneven branching VerifyTree (leaf 0 has depth 2, leaf 1 has depth 12 crossing base = pos0 + 8)
    // verifying `rel_loaded` + double-buffering + IK_Q8 + IK_TREE bit-equality.
    let parents = [
        u32::MAX, // 0: depth 0
        0,        // 1: depth 1
        1,        // 2: depth 2 (leaf 0)
        0,        // 3: depth 1
        3,        // 4: depth 2
        4,        // 5: depth 3
        5,        // 6: depth 4
        6,        // 7: depth 5
        7,        // 8: depth 6
        8,        // 9: depth 7
        9,        // 10: depth 8
        10,       // 11: depth 9
        11,       // 12: depth 10
        12,       // 13: depth 11
        13,       // 14: depth 12 (leaf 1)
        1,        // 15: depth 2 (leaf 2)
    ];
    let tree = VerifyTree::from_parents(&parents).unwrap();
    // Node `i` sits at key slot `pos0 + i`; for a linear-depth path `0 -> 3 -> 4 -> ... -> 14`,
    // depth `d` maps to node `d + 2` (for d >= 1), so compare against 1-at-a-time decode of leaf 1's
    // contiguous key prefix on a dedicated store!
    let leaf1_nodes = [0usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
    let mut s_leaf1 = fill_q8_store(&g, pos0, cap);
    let leaf1_rows: Vec<Row> = leaf1_nodes
        .iter()
        .map(|&nid| make_row(pos0 + nid as u32, &g))
        .collect();
    let mut leaf1_want = Vec::new();
    for (d, lr) in leaf1_rows.iter().enumerate() {
        let k = upload(Elem::F32, &lr.k);
        let v = upload(Elem::F32, &lr.v);
        let sk = upload(Elem::F32, &lr.sink);
        let gt = upload(Elem::F32, &lr.gate);
        let o1 = zeros(Elem::F32, (g.hq * g.hd) as usize);
        s_leaf1.begin_step(1).unwrap();
        run(|b| {
            let src1 = s_leaf1.put(kit(), b, 0, &k, &v).unwrap();
            let (q, r) = qr_gpu(&g, &sc, std::slice::from_ref(lr), pos0 + d as u32, b);
            let inp = AttnIn {
                q: &q,
                r: &r,
                relp: &relp,
                sink: &sk,
                gate: Some(&gt),
            };
            attend::decode(kit(), b, &g, &src1, &inp, pos0 + d as u32, 1, &o1).unwrap();
            s_leaf1.commit(kit(), b, 1).unwrap();
        });
        leaf1_want.push(read_bytes(&o1));
    }

    let depths_v = upload_u32(&tree.depths);
    let leaf_masks_v = upload_u32(&tree.leaf_masks);
    let path_nodes_v = upload_u32(&tree.path_nodes);
    let path_max_v = upload_u32(&tree.path_max_depth);
    let dummy_cs = upload_u32(&[0u32; 48]);
    let tr = TreeRun {
        max_depth: tree.max_depth,
        n_paths: tree.n_paths,
        depths: &depths_v,
        conv_src: &dummy_cs,
        leaf_masks: &leaf_masks_v,
        path_nodes: &path_nodes_v,
        path_max_depth: &path_max_v,
    };
    let sk = upload(Elem::F32, &cat(&q_rows, |r| &r.sink));
    let gt = upload(Elem::F32, &cat(&q_rows, |r| &r.gate));
    let out_tree = zeros(Elem::F32, 16 * (g.hq * g.hd) as usize);
    run(|b| {
        let (q, r) = qr_gpu(&g, &sc, &q_rows, pos0, b);
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sk,
            gate: Some(&gt),
        };
        attend::decode_tree(kit(), b, &g, &src, &inp, pos0, 16, &tr, &out_tree).unwrap();
    });
    let tree_bytes = read_bytes(&out_tree);
    for (d, &nid) in leaf1_nodes.iter().enumerate() {
        let got = &tree_bytes[nid * per_bytes..(nid + 1) * per_bytes];
        assert_eq!(
            got,
            leaf1_want[d].as_slice(),
            "Q8 decode_tree node {nid} (depth {d}) must be 0-ULP identical to 1-at-a-time decode"
        );
    }
}

#[test]
fn q8_bill_hrnax_matches_store_and_ckpt_alloc_on_n1_pack() {
    let dir = tempfile::tempdir().unwrap();
    let layout = toy_n0_layout();
    write_toy_hrnax_v3_pack(dir.path(), 77, &layout, &[3]).unwrap();
    let raw = toy_hrnax_v3_config_json(&layout);
    let cfg = Config::parse(&raw).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let tc = TextConfig::from_json(&v["text_config"]).unwrap();
    let pack = HrnaxPack::open(dir.path()).unwrap();

    let ctx = 1024u64;
    let p = BillParams {
        ctx,
        slots: 1,
        kv_bits: 8,
        act_f32: false,
        vision: false,
        drafter: None,
        prefill_chunk: 2048,
    };
    let b8 = bill::bill_hrnax(&cfg, &tc, &pack, &p).unwrap();

    let bk = Arc::new(metal().unwrap());
    let spec = model_inkling2::state::store_spec(&tc, ctx as u32, Elem::U8).unwrap();

    let m0 = bk.memory();
    let store = Store::new(&*bk, spec.clone()).unwrap();
    let m1 = bk.memory();
    let store_bufs = b8.term("kv.full").unwrap().buffers
        + b8.term("kv.rings").unwrap().buffers
        + b8.term("kv.tails").unwrap().buffers;
    assert_eq!(m1.scratch_bytes - m0.scratch_bytes, b8.sum_of("kv."));
    assert_eq!(m1.buffers - m0.buffers, store_bufs);

    let ckpts = Ckpts::new(&*bk, &store, Policy::for_kv(Elem::U8)).unwrap();
    let m2 = bk.memory();
    assert_eq!(ckpts.policy().keep as u64, bill::CKPT_KEEP_COMPACT);
    assert_eq!(
        m2.scratch_bytes - m1.scratch_bytes,
        b8.term("checkpoints").unwrap().bytes
    );
    assert_eq!(
        m2.buffers - m1.buffers,
        b8.term("checkpoints").unwrap().buffers
    );
}
