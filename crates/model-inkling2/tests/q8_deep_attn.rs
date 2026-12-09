//! High-occupancy `IK_Q8` deep-context decode/verify attention verification (`PLAN-codex-hardening` T2 / T2b):
//! 1. Strict 0-ULP bit-equality of `NAX2_PART_Q8_COOP*` (`QG = 128`, `window = 0` on NAX hardware)
//!    and compact-tile `DSIMD_PART_Q8*` (`QG < 128` or sliding `window > 0`) against:
//!    - `rows = 1` reference across `rows = 1, 2, 4, 7, 8, 15, 16` (and `20` for multi-tile shared),
//!    - monolithic `decode` / `decode_tree` at chunk-aligned shared prefix boundaries,
//!    - exact host-dequantized `F32` KV (`0-ULP` on `DecodeSimd`, `<= 1e-6` on `NAX2` `F32 Q`);
//! 2. Extreme scale magnitudes (`1e-6`, `1e+4`, zero, and mixed across tiles) for both `F32` and `F16`
//!    queries, parity against `PART_Q8_RANGE*` / `PART_Q8_SHARED_GENERIC` (`QG = 2` fallback) and the
//!    CPU `f64` oracle (`twin::attend_row`), across `QG ∈ {4, 8, 16, 32, 64, 128}`, `window = 0`
//!    (full) and `window = 1024` (sliding ring wraparound), non-aligned chunk boundaries, and deep
//!    `pos0 >= 33K` (`nch >= 64`, `NSG = 8` combine/fold);
//! 3. `#[ignore]` synthetic `4K / 32K / 131K / 450K` Inkling 2 Mini Q8 KV bandwidth microbenchmark.

#![cfg(target_os = "macos")]

mod gpu;

use std::time::Instant;

use gpu::*;
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, View};
use model_inkling2::attend::{self, AttnIn, Geometry, KvSrc, Q8Scales};
use model_inkling2::small;
use model_inkling2::tree::{TreeRun, VerifyTree};
use model_inkling2::twin::{KeysIn, RowIn, Variant, attend_row};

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

fn upload_u8(vals: &[u8]) -> V {
    let b = backend();
    let buf = b
        .alloc(vals.len().max(16) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, vals).unwrap();
    View::new(buf, Elem::U8, vals.len() as u64)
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

/// Deterministic `u8` codes covering the full signed `i8` domain (`-128..=127`) including extreme
/// values `-128`, `-1`, `0`, `1`, `127` so any sign-extension or byte-order defect triggers loudly.
fn make_i8_codes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1357_2468;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let code = match i % 127 {
            0 => (-128i8) as u8,
            1 => (-1i8) as u8,
            2 => 0u8,
            3 => 1u8,
            4 => 127u8,
            _ => (z & 0xff) as u8,
        };
        out.push(code);
    }
    out
}

/// Deterministic non-zero positive `f32` scales (with a small fraction of distinct magnitudes to
/// expose any wrong group/head/slot scale lookup).
fn make_scales(seed: u64, len: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x243F_6A88_85A3_08D3;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u64 << 24) as f32); // [0, 1)
        out.push(0.004 + u * 0.025);
    }
    out
}

struct QuantPair {
    q8: KvSrc<B>,
    f32_ref: KvSrc<B>,
    k_codes: Vec<u8>,
    v_codes: Vec<u8>,
    k_scales: Vec<f32>,
    v_scales: Vec<f32>,
    k_f64: Vec<Vec<f64>>,
    v_f64: Vec<Vec<f64>>,
}

/// Builds a Q8 KV ring/buffer (`cap`, `origin`) populated for positions `0..total_keys` (wrapping
/// modulo `cap` from `origin` when `total_keys > cap`) along with its exact host-dequantized
/// `Elem::F32` twin and `f64` oracle vectors for positions `0..total_keys`.
fn build_q8_and_f32_kv(
    g: &Geometry,
    total_keys: u32,
    cap: u32,
    origin: u32,
    qg: u32,
    seed: u64,
    with_f64: bool,
) -> QuantPair {
    let w = (g.hkv * g.hd) as usize;
    let sc_per_row = w / qg as usize;
    let cap_usize = cap as usize;
    let mut k_codes = vec![0u8; cap_usize * w];
    let mut v_codes = vec![0u8; cap_usize * w];
    let mut k_scales = vec![0.0f32; cap_usize * sc_per_row];
    let mut v_scales = vec![0.0f32; cap_usize * sc_per_row];
    let mut k_f32 = vec![0.0f32; cap_usize * w];
    let mut v_f32 = vec![0.0f32; cap_usize * w];
    let mut k_f64 = if with_f64 {
        vec![vec![0.0f64; w]; total_keys as usize]
    } else {
        Vec::new()
    };
    let mut v_f64 = if with_f64 {
        vec![vec![0.0f64; w]; total_keys as usize]
    } else {
        Vec::new()
    };

    for pos in 0..total_keys {
        let kc = make_i8_codes(seed.wrapping_add(u64::from(pos) * 2 + 1), w);
        let vc = make_i8_codes(seed.wrapping_add(u64::from(pos) * 2 + 2), w);
        let ks = make_scales(seed.wrapping_add(u64::from(pos) * 2 + 10_001), sc_per_row);
        let vs = make_scales(seed.wrapping_add(u64::from(pos) * 2 + 10_002), sc_per_row);
        if with_f64 {
            let kf = &mut k_f64[pos as usize];
            let vf = &mut v_f64[pos as usize];
            for e in 0..w {
                kf[e] = f64::from(f32::from(kc[e] as i8) * ks[e / qg as usize]);
                vf[e] = f64::from(f32::from(vc[e] as i8) * vs[e / qg as usize]);
            }
        }
        if pos >= origin {
            let slot = ((pos - origin) % cap) as usize;
            k_codes[slot * w..(slot + 1) * w].copy_from_slice(&kc);
            v_codes[slot * w..(slot + 1) * w].copy_from_slice(&vc);
            k_scales[slot * sc_per_row..(slot + 1) * sc_per_row].copy_from_slice(&ks);
            v_scales[slot * sc_per_row..(slot + 1) * sc_per_row].copy_from_slice(&vs);
            for e in 0..w {
                k_f32[slot * w + e] = f32::from(kc[e] as i8) * ks[e / qg as usize];
                v_f32[slot * w + e] = f32::from(vc[e] as i8) * vs[e / qg as usize];
            }
        }
    }

    let q8 = KvSrc {
        k: upload_u8(&k_codes),
        v: upload_u8(&v_codes),
        cap,
        origin,
        scales: Some(Q8Scales {
            k: upload(Elem::F32, &k_scales),
            v: upload(Elem::F32, &v_scales),
            group: qg,
        }),
    };
    let f32_ref = KvSrc {
        k: upload(Elem::F32, &k_f32),
        v: upload(Elem::F32, &v_f32),
        cap,
        origin,
        scales: None,
    };
    QuantPair {
        q8,
        f32_ref,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        k_f64,
        v_f64,
    }
}

/// Expands a Q8 source's scales (`qg >= 4`) to equivalent `group = 2` scales so `can_use_decode_simd`
/// returns `false` and forces `PART_Q8_RANGE` / `PART_Q8_RANGE_TREE` / `PART_Q8_SHARED_GENERIC`
/// with bit-identical dequantized K/V values.
fn expand_q8_to_group2(pair: &QuantPair, qg: u32) -> KvSrc<B> {
    assert!(qg >= 2 && qg.is_multiple_of(2));
    let rep = (qg / 2) as usize;
    let ks2: Vec<f32> = pair
        .k_scales
        .iter()
        .flat_map(|&s| std::iter::repeat_n(s, rep))
        .collect();
    let vs2: Vec<f32> = pair
        .v_scales
        .iter()
        .flat_map(|&s| std::iter::repeat_n(s, rep))
        .collect();
    KvSrc {
        k: pair.q8.k.clone(),
        v: pair.q8.v.clone(),
        cap: pair.q8.cap,
        origin: pair.q8.origin,
        scales: Some(Q8Scales {
            k: upload(Elem::F32, &ks2),
            v: upload(Elem::F32, &vs2),
            group: 2,
        }),
    }
}

struct QueryPack {
    q: Vec<f32>,
    r: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
    q_v: V,
    r_v: V,
    sink_v: V,
    gate_v: V,
}

fn make_queries(g: &Geometry, rows: u32, q_elem: Elem, seed: u64) -> QueryPack {
    let n = rows as usize;
    let q = values(seed + 1, n * (g.hq * g.hd) as usize, q_elem, 0.8);
    let r = values(seed + 2, n * (g.hq * g.dr) as usize, Elem::F32, 0.6);
    let sink = values(seed + 3, n * g.hq as usize, Elem::F32, 0.5);
    let gate = values(seed + 4, n * (g.hq * g.hd) as usize, Elem::F32, 0.7);
    QueryPack {
        q_v: upload(q_elem, &q),
        r_v: upload(Elem::F32, &r),
        sink_v: upload(Elem::F32, &sink),
        gate_v: upload(Elem::F32, &gate),
        q,
        r,
        sink,
        gate,
    }
}

fn slice_query(qp: &QueryPack, g: &Geometry, r0: u32, rows: u32) -> (V, V, V, V) {
    let q_per = u64::from(g.hq * g.hd);
    let r_per = u64::from(g.hq * g.dr);
    let s_per = u64::from(g.hq);
    (
        qp.q_v.slice(u64::from(r0) * q_per, u64::from(rows) * q_per),
        qp.r_v.slice(u64::from(r0) * r_per, u64::from(rows) * r_per),
        qp.sink_v
            .slice(u64::from(r0) * s_per, u64::from(rows) * s_per),
        qp.gate_v
            .slice(u64::from(r0) * q_per, u64::from(rows) * q_per),
    )
}

#[test]
fn q8_dsimd_zero_ulp_plain_and_sliding_across_rows_and_qg() {
    let rel_len = 1024u32;
    let dr = 16u32;
    let relp_host = values(7701, (dr * rel_len) as usize, Elem::BF16, 0.25);
    let relp = upload(Elem::BF16, &relp_host);
    let relp_f64 = f64s(&relp_host);

    // 1. Full (window=0) + sliding (window=1024, ring wraparound) across QG ∈ {128, 64, 32, 16, 8, 4}
    //    and rows ∈ {1, 2, 7, 8, 15, 16}.
    let cases = [
        // (name, window, pos0, cap, origin, qgs)
        (
            "full_single_chunk",
            0u32,
            100u32,
            160u32,
            0u32,
            &[128u32, 32][..],
        ),
        (
            "full_chunk_edge_509",
            0u32,
            509u32,
            560u32,
            0u32,
            &[128u32, 64, 32, 16, 8, 4][..],
        ),
        (
            "full_rel_edge_1020",
            0u32,
            1020u32,
            1060u32,
            0u32,
            &[128u32, 32, 16][..],
        ),
        (
            "sliding_ring_wrap_1531",
            1024u32,
            1531u32,
            1056u32,
            0u32,
            &[128u32, 64, 32, 16][..],
        ),
    ];

    for (name, window, pos0, cap, origin, qgs) in cases {
        let g = Geometry {
            hq: 6,
            hkv: 2,
            hd: 128,
            dr,
            rel_len,
            window,
            scale: (1.0 / 128f64.sqrt()) as f32,
        };
        let qp = make_queries(&g, 16, Elem::F32, 8100 + u64::from(pos0));
        let per = (g.hq * g.hd) as usize;
        let per_bytes = per * 4;

        for &qg in qgs {
            let pair = build_q8_and_f32_kv(
                &g,
                pos0 + 16,
                cap,
                origin,
                qg,
                9200 + u64::from(pos0) + u64::from(qg),
                true,
            );

            // 1-at-a-time Q8 decode baseline for rows 0..16.
            let mut one_by_one_q8 = Vec::with_capacity(16 * per_bytes);
            for i in 0..16u32 {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, i, 1);
                let out1 = zeros(Elem::F32, per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode(kit(), b, &g, &pair.q8, &inp, pos0 + i, 1, &out1).unwrap();
                });
                one_by_one_q8.extend_from_slice(&read_bytes(&out1));
            }

            // Check rows ∈ {1, 2, 4, 7, 8, 15, 16} for strict 0-ULP row invariance AND parity vs F32 dequant
            // (0-ULP on DecodeSimd paths; <= 1e-6 rel_rms when QG=128 full-attn routes to NAX2).
            let uses_nax2 = window == 0 && qg == 128 && kit().has_nax();
            for rows in [1u32, 2, 4, 7, 8, 15, 16] {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, 0, rows);
                let out_q8 = zeros(Elem::F32, rows as usize * per);
                let out_f32 = zeros(Elem::F32, rows as usize * per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode(kit(), b, &g, &pair.q8, &inp, pos0, rows, &out_q8).unwrap();
                    attend::decode(kit(), b, &g, &pair.f32_ref, &inp, pos0, rows, &out_f32)
                        .unwrap();
                });
                let q8_bytes = read_bytes(&out_q8);
                if uses_nax2 {
                    let err = rel_rms(&read_f32(&out_q8), &f64s(&read_f32(&out_f32)));
                    assert!(
                        err <= 1e-6,
                        "{name} QG={qg} rows={rows}: NAX2_PART_Q8 vs F32 DecodeSimd rel_rms={err:e}"
                    );
                } else {
                    let f32_bytes = read_bytes(&out_f32);
                    assert_eq!(
                        q8_bytes, f32_bytes,
                        "{name} QG={qg} rows={rows}: DSIMD_PART_Q8 must be 0-ULP identical to F32 dequant DSIMD_PART"
                    );
                }
                assert_eq!(
                    q8_bytes,
                    one_by_one_q8[..rows as usize * per_bytes],
                    "{name} QG={qg} rows={rows}: Q8 decode({rows}) must be 0-ULP identical to {rows}x decode(1)"
                );
            }

            // Verify against CPU f64 oracle on sample rows (0, 7, 15).
            let out16 = zeros(Elem::F32, 16 * per);
            run(|b| {
                let inp = AttnIn {
                    q: &qp.q_v,
                    r: &qp.r_v,
                    relp: &relp,
                    sink: &qp.sink_v,
                    gate: Some(&qp.gate_v),
                };
                attend::decode(kit(), b, &g, &pair.q8, &inp, pos0, 16, &out16).unwrap();
            });
            let got16 = read_f32(&out16);
            for i in [0usize, 7, 15] {
                let p = pos0 as usize + i;
                let want = twin_row(
                    &g,
                    p,
                    &f64s(&qp.q[i * per..(i + 1) * per]),
                    &f64s(&qp.r[i * (g.hq * g.dr) as usize..(i + 1) * (g.hq * g.dr) as usize]),
                    &f64s(&qp.sink[i * g.hq as usize..(i + 1) * g.hq as usize]),
                    Some(&f64s(&qp.gate[i * per..(i + 1) * per])),
                    &relp_f64,
                    &pair.k_f64[..=p],
                    &pair.v_f64[..=p],
                );
                let err = rel_rms(&got16[i * per..(i + 1) * per], &want);
                assert!(
                    err <= 1e-5,
                    "{name} QG={qg} row {i}: DSIMD_PART_Q8 vs f64 oracle rel_rms={err:e}"
                );
            }
        }
    }

    // Also verify F16 Q + BF16 Out + gate=None under QG=128 (NAX2) & QG=32 (DecodeSimd):
    // strict 0-ULP row invariance for both, 0-ULP vs F32 for QG=32, and tight parity for QG=128.
    let g = Geometry::inkling2_mini(false);
    let pos0 = 510u32;
    let qp_f16 = make_queries(&g, 8, Elem::F16, 4444);
    let per_ik = (g.hq * g.hd) as usize;
    for qg in [128u32, 32] {
        let pair = build_q8_and_f32_kv(&g, pos0 + 8, 560, 0, qg, 5555 + u64::from(qg), false);
        let out_q8 = zeros(Elem::BF16, 8 * per_ik);
        let out_f32 = zeros(Elem::BF16, 8 * per_ik);
        let mut solo_f16 = Vec::with_capacity(8 * per_ik * 2);
        for i in 0..8u32 {
            let (qv, rv, sv, _) = slice_query(&qp_f16, &g, i, 1);
            let o1 = zeros(Elem::BF16, per_ik);
            run(|b| {
                let inp = AttnIn {
                    q: &qv,
                    r: &rv,
                    relp: &relp,
                    sink: &sv,
                    gate: None,
                };
                attend::decode(kit(), b, &g, &pair.q8, &inp, pos0 + i, 1, &o1).unwrap();
            });
            solo_f16.extend_from_slice(&read_bytes(&o1));
        }
        run(|b| {
            let inp = AttnIn {
                q: &qp_f16.q_v,
                r: &qp_f16.r_v,
                relp: &relp,
                sink: &qp_f16.sink_v,
                gate: None,
            };
            attend::decode(kit(), b, &g, &pair.q8, &inp, pos0, 8, &out_q8).unwrap();
            attend::decode(kit(), b, &g, &pair.f32_ref, &inp, pos0, 8, &out_f32).unwrap();
        });
        let q8_b = read_bytes(&out_q8);
        assert_eq!(
            q8_b, solo_f16,
            "Inkling2 full shape QG={qg} F16-Q BF16-Out decode(8) must be 0-ULP vs 8x decode(1)"
        );
        if qg == 128 && kit().has_nax() {
            let err = rel_rms(&read_f32(&out_q8), &f64s(&read_f32(&out_f32)));
            eprintln!("Inkling2 QG=128 F16-Q BF16-Out NAX2 vs DecodeSimd rel_rms={err:e}");
            assert!(
                err <= 1e-3,
                "Inkling2 full shape QG=128 F16-Q BF16-Out NAX2 vs F32 DecodeSimd rel_rms={err:e}"
            );
        } else {
            assert_eq!(
                q8_b,
                read_bytes(&out_f32),
                "Inkling2 full shape QG={qg} F16-Q BF16-Out no-gate must be 0-ULP vs F32 dequant"
            );
        }
    }
}

#[test]
fn q8_dsimd_zero_ulp_tree_across_qg_and_windows() {
    let rel_len = 1024u32;
    let dr = 16u32;
    let relp_host = values(7702, (dr * rel_len) as usize, Elem::BF16, 0.25);
    let relp = upload(Elem::BF16, &relp_host);
    let relp_f64 = f64s(&relp_host);

    // Uneven 16-node VerifyTree:
    // - leaf 0: 0 -> 1 -> 2 (depth 2)
    // - leaf 1: 0 -> 3 -> 4 -> ... -> 14 (depth 12, crosses SB=8 tile & chunk boundary)
    // - leaf 2: 0 -> 1 -> 15 (depth 2)
    let parents = [u32::MAX, 0, 1, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1];
    let tree = VerifyTree::from_parents(&parents).unwrap();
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
    let leaf1_nodes = [0usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

    for (name, window, pos0, cap) in [
        ("full_tree_509", 0u32, 509u32, 560u32),
        ("sliding_tree_1531", 1024u32, 1531u32, 1056u32),
    ] {
        let g = Geometry {
            hq: 6,
            hkv: 2,
            hd: 128,
            dr,
            rel_len,
            window,
            scale: (1.0 / 128f64.sqrt()) as f32,
        };
        let w = (g.hkv * g.hd) as usize;
        let per = (g.hq * g.hd) as usize;
        let per_bytes = per * 4;
        let qp = make_queries(&g, 16, Elem::F32, 6100 + u64::from(pos0));

        for qg in [128u32, 64, 32, 16] {
            let pair = build_q8_and_f32_kv(
                &g,
                pos0 + 16,
                cap,
                0,
                qg,
                6200 + u64::from(pos0) + u64::from(qg),
                true,
            );
            let out_q8 = zeros(Elem::F32, 16 * per);
            let out_f32 = zeros(Elem::F32, 16 * per);
            run(|b| {
                let inp = AttnIn {
                    q: &qp.q_v,
                    r: &qp.r_v,
                    relp: &relp,
                    sink: &qp.sink_v,
                    gate: Some(&qp.gate_v),
                };
                attend::decode_tree(kit(), b, &g, &pair.q8, &inp, pos0, 16, &tr, &out_q8).unwrap();
                attend::decode_tree(kit(), b, &g, &pair.f32_ref, &inp, pos0, 16, &tr, &out_f32)
                    .unwrap();
            });
            let tree_q8_bytes = read_bytes(&out_q8);
            if window == 0 && qg == 128 && kit().has_nax() {
                let err = rel_rms(&read_f32(&out_q8), &f64s(&read_f32(&out_f32)));
                assert!(
                    err <= 1e-6,
                    "{name} QG={qg}: NAX2_PART_Q8_TREE vs F32 DecodeSimd rel_rms={err:e}"
                );
            } else {
                let tree_f32_bytes = read_bytes(&out_f32);
                assert_eq!(
                    tree_q8_bytes, tree_f32_bytes,
                    "{name} QG={qg}: DSIMD_PART_Q8_TREE must be 0-ULP identical to F32 dequant DSIMD_PART_TREE"
                );
            }

            // Build contiguous branch-1 Q8 store so each depth `d` on leaf 1 matches 1-at-a-time decode(1).
            let sc_per = w / qg as usize;
            let mut b1_kc = pair.k_codes.clone();
            let mut b1_vc = pair.v_codes.clone();
            let mut b1_ks = pair.k_scales.clone();
            let mut b1_vs = pair.v_scales.clone();
            let mut b1_kf64 = pair.k_f64[..pos0 as usize].to_vec();
            let mut b1_vf64 = pair.v_f64[..pos0 as usize].to_vec();
            for (d, &nid) in leaf1_nodes.iter().enumerate() {
                let src_slot = (pos0 as usize + nid) % cap as usize;
                let dst_slot = (pos0 as usize + d) % cap as usize;
                b1_kc[dst_slot * w..(dst_slot + 1) * w]
                    .copy_from_slice(&pair.k_codes[src_slot * w..(src_slot + 1) * w]);
                b1_vc[dst_slot * w..(dst_slot + 1) * w]
                    .copy_from_slice(&pair.v_codes[src_slot * w..(src_slot + 1) * w]);
                b1_ks[dst_slot * sc_per..(dst_slot + 1) * sc_per]
                    .copy_from_slice(&pair.k_scales[src_slot * sc_per..(src_slot + 1) * sc_per]);
                b1_vs[dst_slot * sc_per..(dst_slot + 1) * sc_per]
                    .copy_from_slice(&pair.v_scales[src_slot * sc_per..(src_slot + 1) * sc_per]);
                b1_kf64.push(pair.k_f64[pos0 as usize + nid].clone());
                b1_vf64.push(pair.v_f64[pos0 as usize + nid].clone());
            }
            let b1_src = KvSrc {
                k: upload_u8(&b1_kc),
                v: upload_u8(&b1_vc),
                cap,
                origin: 0,
                scales: Some(Q8Scales {
                    k: upload(Elem::F32, &b1_ks),
                    v: upload(Elem::F32, &b1_vs),
                    group: qg,
                }),
            };
            let tree_q8_f32 = read_f32(&out_q8);
            for (d, &nid) in leaf1_nodes.iter().enumerate() {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, nid as u32, 1);
                let out1 = zeros(Elem::F32, per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode(kit(), b, &g, &b1_src, &inp, pos0 + d as u32, 1, &out1).unwrap();
                });
                assert_eq!(
                    &tree_q8_bytes[nid * per_bytes..(nid + 1) * per_bytes],
                    read_bytes(&out1).as_slice(),
                    "{name} QG={qg} node {nid} (depth {d}): tree must be 0-ULP vs decode(1)"
                );
                if d == 0 || d == 6 || d == 12 {
                    let p = pos0 as usize + d;
                    let want = twin_row(
                        &g,
                        p,
                        &f64s(&qp.q[nid * per..(nid + 1) * per]),
                        &f64s(
                            &qp.r[nid * (g.hq * g.dr) as usize..(nid + 1) * (g.hq * g.dr) as usize],
                        ),
                        &f64s(&qp.sink[nid * g.hq as usize..(nid + 1) * g.hq as usize]),
                        Some(&f64s(&qp.gate[nid * per..(nid + 1) * per])),
                        &relp_f64,
                        &b1_kf64[..=p],
                        &b1_vf64[..=p],
                    );
                    let err = rel_rms(&tree_q8_f32[nid * per..(nid + 1) * per], &want);
                    assert!(
                        err <= 1e-5,
                        "{name} QG={qg} node {nid} vs f64 oracle rel_rms={err:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn q8_dsimd_zero_ulp_shared_prefix_and_part_q8_range_parity() {
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let relp_host = values(7703, (g.dr * g.rel_len) as usize, Elem::BF16, 0.25);
    let relp = upload(Elem::BF16, &relp_host);
    let relp_f64 = f64s(&relp_host);
    let per = (g.hq * g.hd) as usize;

    let tree = VerifyTree::from_parents(&[u32::MAX, 0, 1, 0, 3, 4, 1, 6]).unwrap();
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

    // Test chunk-aligned (512, 1024) AND non-aligned (300, 517) shared prefixes across QG ∈ {128, 64, 32, 16}.
    for &(prefix_len, extra) in &[(300u32, 45u32), (512, 60), (517, 1100), (1024, 33)] {
        let pos0 = prefix_len + extra;
        let total = pos0 + 20;
        let qp = make_queries(&g, 20, Elem::F32, 5100 + u64::from(prefix_len));
        let aligned = prefix_len.is_multiple_of(attend::ATTN_CHUNK);

        for qg in [128u32, 64, 32, 16] {
            let mono = build_q8_and_f32_kv(
                &g,
                total,
                total + 16,
                0,
                qg,
                5200 + u64::from(prefix_len) + u64::from(qg),
                true,
            );
            // Separate private store starting at origin = prefix_len (matching real 2-region layout).
            let priv_cap = total - prefix_len + 16;
            let w = (g.hkv * g.hd) as usize;
            let sc_per = w / qg as usize;
            let priv_rows = (total - prefix_len) as usize;
            let mut pk_c = vec![0u8; priv_cap as usize * w];
            let mut pv_c = vec![0u8; priv_cap as usize * w];
            let mut pk_s = vec![0.0f32; priv_cap as usize * sc_per];
            let mut pv_s = vec![0.0f32; priv_cap as usize * sc_per];
            let mut pk_f = vec![0.0f32; priv_cap as usize * w];
            let mut pv_f = vec![0.0f32; priv_cap as usize * w];
            for i in 0..priv_rows {
                let src_i = prefix_len as usize + i;
                pk_c[i * w..(i + 1) * w].copy_from_slice(&mono.k_codes[src_i * w..(src_i + 1) * w]);
                pv_c[i * w..(i + 1) * w].copy_from_slice(&mono.v_codes[src_i * w..(src_i + 1) * w]);
                pk_s[i * sc_per..(i + 1) * sc_per]
                    .copy_from_slice(&mono.k_scales[src_i * sc_per..(src_i + 1) * sc_per]);
                pv_s[i * sc_per..(i + 1) * sc_per]
                    .copy_from_slice(&mono.v_scales[src_i * sc_per..(src_i + 1) * sc_per]);
                for e in 0..w {
                    pk_f[i * w + e] =
                        f32::from(pk_c[i * w + e] as i8) * pk_s[i * sc_per + e / qg as usize];
                    pv_f[i * w + e] =
                        f32::from(pv_c[i * w + e] as i8) * pv_s[i * sc_per + e / qg as usize];
                }
            }
            let priv_q8 = KvSrc {
                k: upload_u8(&pk_c),
                v: upload_u8(&pv_c),
                cap: priv_cap,
                origin: prefix_len,
                scales: Some(Q8Scales {
                    k: upload(Elem::F32, &pk_s),
                    v: upload(Elem::F32, &pv_s),
                    group: qg,
                }),
            };
            let priv_f32 = KvSrc {
                k: upload(Elem::F32, &pk_f),
                v: upload(Elem::F32, &pv_f),
                cap: priv_cap,
                origin: prefix_len,
                scales: None,
            };

            // A. Direct DSIMD_PART_Q8_SHARED row invariance across rows ∈ {1, 2, 7, 8, 15, 16, 20}
            //    and 0-ULP vs F32 DSIMD_PART_SHARED!
            let nch_a = attend::decode_shared_prefix_nch(prefix_len);
            let part_row_elems = (g.hq * nch_a * (g.hd + 2)) as usize;
            let part_row_bytes = part_row_elems * 4;
            let mut row_positions = Vec::with_capacity(20);
            for i in 0..20u32 {
                // Mix varied positions (some within rel_len, some beyond rel_len, spanning > 25 tokens)
                row_positions.push(prefix_len + (i * 7));
            }
            let mut one_by_one_part = Vec::with_capacity(20 * part_row_bytes);
            for (i, &rp) in row_positions.iter().enumerate() {
                let (qv, rv, _, _) = slice_query(&qp, &g, i as u32, 1);
                let rp_v = upload_u32(&[rp]);
                let p1 = zeros(Elem::F32, part_row_elems);
                run(|b| {
                    attend::decode_shared_prefix_part(
                        kit(),
                        b,
                        &g,
                        &mono.q8,
                        prefix_len,
                        &qv,
                        &rv,
                        &relp,
                        &rp_v,
                        1,
                        &p1,
                    )
                    .unwrap();
                });
                one_by_one_part.extend_from_slice(&read_bytes(&p1));
            }
            let uses_nax2 = qg == 128 && kit().has_nax();
            for rows in [1u32, 2, 4, 7, 8, 15, 16, 20] {
                let (qv, rv, _, _) = slice_query(&qp, &g, 0, rows);
                let rp_v = upload_u32(&row_positions[..rows as usize]);
                let pq8 = zeros(Elem::F32, rows as usize * part_row_elems);
                let pf32 = zeros(Elem::F32, rows as usize * part_row_elems);
                run(|b| {
                    attend::decode_shared_prefix_part(
                        kit(),
                        b,
                        &g,
                        &mono.q8,
                        prefix_len,
                        &qv,
                        &rv,
                        &relp,
                        &rp_v,
                        rows,
                        &pq8,
                    )
                    .unwrap();
                    attend::decode_shared_prefix_part(
                        kit(),
                        b,
                        &g,
                        &mono.f32_ref,
                        prefix_len,
                        &qv,
                        &rv,
                        &relp,
                        &rp_v,
                        rows,
                        &pf32,
                    )
                    .unwrap();
                });
                let pq8_b = read_bytes(&pq8);
                if uses_nax2 {
                    let err = rel_rms(&read_f32(&pq8), &f64s(&read_f32(&pf32)));
                    assert!(
                        err <= 1e-6,
                        "P={prefix_len} QG={qg} rows={rows}: NAX2_PART_Q8_SHARED vs F32 rel_rms={err:e}"
                    );
                } else {
                    assert_eq!(
                        pq8_b,
                        read_bytes(&pf32),
                        "P={prefix_len} QG={qg} rows={rows}: DSIMD_PART_Q8_SHARED must be 0-ULP vs F32"
                    );
                }
                assert_eq!(
                    pq8_b,
                    one_by_one_part[..rows as usize * part_row_bytes],
                    "P={prefix_len} QG={qg} rows={rows}: Q8 shared_prefix_part row invariance failed"
                );
            }

            // B. End-to-end decode_2region & decode_2region_tree vs F32, monolithic decode,
            //    PART_Q8_RANGE / PART_Q8_RANGE_TREE / PART_Q8_SHARED_GENERIC (via QG=2), and f64 oracle!
            let rows = 8u32;
            let (qv, rv, sv, gv) = slice_query(&qp, &g, 0, rows);
            let out_2r_q8 = zeros(Elem::F32, rows as usize * per);
            let out_2r_f32 = zeros(Elem::F32, rows as usize * per);
            let out_mono = zeros(Elem::F32, rows as usize * per);
            let out_tree_2r_q8 = zeros(Elem::F32, rows as usize * per);
            let out_tree_2r_f32 = zeros(Elem::F32, rows as usize * per);
            let out_tree_mono = zeros(Elem::F32, rows as usize * per);
            run(|b| {
                let inp = AttnIn {
                    q: &qv,
                    r: &rv,
                    relp: &relp,
                    sink: &sv,
                    gate: Some(&gv),
                };
                attend::decode_2region(
                    kit(),
                    b,
                    &g,
                    &mono.q8,
                    prefix_len,
                    &priv_q8,
                    &inp,
                    pos0,
                    rows,
                    &out_2r_q8,
                )
                .unwrap();
                attend::decode_2region(
                    kit(),
                    b,
                    &g,
                    &mono.f32_ref,
                    prefix_len,
                    &priv_f32,
                    &inp,
                    pos0,
                    rows,
                    &out_2r_f32,
                )
                .unwrap();
                attend::decode(kit(), b, &g, &mono.q8, &inp, pos0, rows, &out_mono).unwrap();

                attend::decode_2region_tree(
                    kit(),
                    b,
                    &g,
                    &mono.q8,
                    prefix_len,
                    &priv_q8,
                    &inp,
                    pos0,
                    rows,
                    &tr,
                    &tree.depths,
                    &out_tree_2r_q8,
                )
                .unwrap();
                attend::decode_2region_tree(
                    kit(),
                    b,
                    &g,
                    &mono.f32_ref,
                    prefix_len,
                    &priv_f32,
                    &inp,
                    pos0,
                    rows,
                    &tr,
                    &tree.depths,
                    &out_tree_2r_f32,
                )
                .unwrap();
                attend::decode_tree(
                    kit(),
                    b,
                    &g,
                    &mono.q8,
                    &inp,
                    pos0,
                    rows,
                    &tr,
                    &out_tree_mono,
                )
                .unwrap();
            });

            if uses_nax2 {
                let e2r = rel_rms(&read_f32(&out_2r_q8), &f64s(&read_f32(&out_2r_f32)));
                let etr = rel_rms(
                    &read_f32(&out_tree_2r_q8),
                    &f64s(&read_f32(&out_tree_2r_f32)),
                );
                assert!(
                    e2r <= 1e-6,
                    "P={prefix_len} QG={qg}: Q8 NAX2 decode_2region vs F32 rel_rms={e2r:e}"
                );
                assert!(
                    etr <= 1e-6,
                    "P={prefix_len} QG={qg}: Q8 NAX2 decode_2region_tree vs F32 rel_rms={etr:e}"
                );
            } else {
                assert_eq!(
                    read_bytes(&out_2r_q8),
                    read_bytes(&out_2r_f32),
                    "P={prefix_len} QG={qg}: Q8 decode_2region must be 0-ULP vs F32"
                );
                assert_eq!(
                    read_bytes(&out_tree_2r_q8),
                    read_bytes(&out_tree_2r_f32),
                    "P={prefix_len} QG={qg}: Q8 decode_2region_tree must be 0-ULP vs F32"
                );
            }
            if aligned {
                assert_eq!(
                    read_bytes(&out_2r_q8),
                    read_bytes(&out_mono),
                    "aligned P={prefix_len} QG={qg}: decode_2region must be 0-ULP vs monolithic decode"
                );
                assert_eq!(
                    read_bytes(&out_tree_2r_q8),
                    read_bytes(&out_tree_mono),
                    "aligned P={prefix_len} QG={qg}: decode_2region_tree must be 0-ULP vs monolithic decode_tree"
                );
            } else {
                let err_2r = rel_rms(&read_f32(&out_2r_q8), &f64s(&read_f32(&out_mono)));
                let err_tr = rel_rms(&read_f32(&out_tree_2r_q8), &f64s(&read_f32(&out_tree_mono)));
                assert!(
                    err_2r <= 1e-6,
                    "P={prefix_len} QG={qg} 2region rel_rms={err_2r:e}"
                );
                assert!(
                    err_tr <= 1e-6,
                    "P={prefix_len} QG={qg} 2region_tree rel_rms={err_tr:e}"
                );
            }

            // C. Direct comparison against PART_Q8_RANGE / PART_Q8_RANGE_TREE / PART_Q8_SHARED_GENERIC
            //    using equivalent QG=2 scales (can_use_decode_simd == false) on QG=32.
            if qg == 32 {
                let sh_g2 = expand_q8_to_group2(&mono, qg);
                let rep = (qg / 2) as usize;
                let pk_s2: Vec<f32> = pk_s
                    .iter()
                    .flat_map(|&s| std::iter::repeat_n(s, rep))
                    .collect();
                let pv_s2: Vec<f32> = pv_s
                    .iter()
                    .flat_map(|&s| std::iter::repeat_n(s, rep))
                    .collect();
                let priv_g2 = KvSrc {
                    k: priv_q8.k.clone(),
                    v: priv_q8.v.clone(),
                    cap: priv_cap,
                    origin: prefix_len,
                    scales: Some(Q8Scales {
                        k: upload(Elem::F32, &pk_s2),
                        v: upload(Elem::F32, &pv_s2),
                        group: 2,
                    }),
                };
                let out_rng = zeros(Elem::F32, rows as usize * per);
                let out_rng_tree = zeros(Elem::F32, rows as usize * per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode_2region(
                        kit(),
                        b,
                        &g,
                        &sh_g2,
                        prefix_len,
                        &priv_g2,
                        &inp,
                        pos0,
                        rows,
                        &out_rng,
                    )
                    .unwrap();
                    attend::decode_2region_tree(
                        kit(),
                        b,
                        &g,
                        &sh_g2,
                        prefix_len,
                        &priv_g2,
                        &inp,
                        pos0,
                        rows,
                        &tr,
                        &tree.depths,
                        &out_rng_tree,
                    )
                    .unwrap();
                });
                let err_rng = rel_rms(&read_f32(&out_2r_q8), &f64s(&read_f32(&out_rng)));
                let err_rng_tr =
                    rel_rms(&read_f32(&out_tree_2r_q8), &f64s(&read_f32(&out_rng_tree)));
                assert!(
                    err_rng <= 1e-6,
                    "P={prefix_len} DSIMD_PART_Q8 vs PART_Q8_RANGE rel_rms={err_rng:e}"
                );
                assert!(
                    err_rng_tr <= 1e-6,
                    "P={prefix_len} DSIMD_PART_Q8_TREE vs PART_Q8_RANGE_TREE rel_rms={err_rng_tr:e}"
                );

                // Also verify against f64 oracle on row 0 and row 7.
                let got_2r = read_f32(&out_2r_q8);
                for i in [0usize, 7] {
                    let p = pos0 as usize + i;
                    let want = twin_row(
                        &g,
                        p,
                        &f64s(&qp.q[i * per..(i + 1) * per]),
                        &f64s(&qp.r[i * (g.hq * g.dr) as usize..(i + 1) * (g.hq * g.dr) as usize]),
                        &f64s(&qp.sink[i * g.hq as usize..(i + 1) * g.hq as usize]),
                        Some(&f64s(&qp.gate[i * per..(i + 1) * per])),
                        &relp_f64,
                        &mono.k_f64[..=p],
                        &mono.v_f64[..=p],
                    );
                    let err = rel_rms(&got_2r[i * per..(i + 1) * per], &want);
                    assert!(
                        err <= 1e-5,
                        "P={prefix_len} row {i}: Q8 decode_2region vs f64 oracle rel_rms={err:e}"
                    );
                }
            }
        }
    }

    // D. Non-divisor QG=256 (divides hkv*hd=256, does NOT divide hd=128) cleanly falls back.
    let pair_256 = build_q8_and_f32_kv(&g, 140, 160, 0, 256, 9999, true);
    let qp1 = make_queries(&g, 2, Elem::F32, 9991);
    let out_256 = zeros(Elem::F32, 2 * per);
    run(|b| {
        let inp = AttnIn {
            q: &qp1.q_v,
            r: &qp1.r_v,
            relp: &relp,
            sink: &qp1.sink_v,
            gate: Some(&qp1.gate_v),
        };
        attend::decode(kit(), b, &g, &pair_256.q8, &inp, 128, 2, &out_256).unwrap();
    });
    let got_256 = read_f32(&out_256);
    let want0 = twin_row(
        &g,
        128,
        &f64s(&qp1.q[..per]),
        &f64s(&qp1.r[..(g.hq * g.dr) as usize]),
        &f64s(&qp1.sink[..g.hq as usize]),
        Some(&f64s(&qp1.gate[..per])),
        &relp_f64,
        &pair_256.k_f64[..=128],
        &pair_256.v_f64[..=128],
    );
    let err_256 = rel_rms(&got_256[..per], &want0);
    assert!(
        err_256 <= 2e-3,
        "QG=256 fallback vs f64 oracle rel_rms={err_256:e}"
    );
}

#[test]
fn q8_dsimd_deep_pos0_nsg8_combine_zero_ulp() {
    // Deep context: pos0 = 33_277 crosses chunk 65 (33_280 = 65 * 512) under chunk = 512
    // (`nch = 65..=66 >= 64`), exercising `ik_attn_combine` NSG=8 (`nch % 8 != 0`), `PART_FOLD`
    // NSG=8, and `!tile_has_rel` across 63+ chunks; and also verifies default adaptive `decode`
    // (`chunk = 1024`) row invariance and cross-tier parity (`rel_rms <= 2e-5`).
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let pos0 = 33_277u32;
    let total = pos0 + 16;
    let prefix_len = 32_768u32; // 64 * 512 (aligned -> exercises PART_FOLD NSG=8!)
    let relp_host = values(7704, (g.dr * g.rel_len) as usize, Elem::BF16, 0.25);
    let relp = upload(Elem::BF16, &relp_host);
    let qp = make_queries(&g, 16, Elem::F32, 33277);
    let per = (g.hq * g.hd) as usize;
    let per_bytes = per * 4;

    for qg in [128u32, 32] {
        let pair = build_q8_and_f32_kv(&g, total, total, 0, qg, 33000 + u64::from(qg), false);

        // 1. Explicit chunk = 512: row 0..=2 are in chunk 64 (nch = 65 >= 64) and row 3..=15 are
        //    in chunk 65 (nch = 66 >= 64), exercising `ik_attn_combine` NSG=8 uneven fold.
        let mut solo_bytes_512 = Vec::with_capacity(16 * per_bytes);
        let mut solo_bytes_adapt = Vec::with_capacity(16 * per_bytes);
        for i in 0..16u32 {
            let (qv, rv, sv, gv) = slice_query(&qp, &g, i, 1);
            let o1_512 = zeros(Elem::F32, per);
            let o1_adapt = zeros(Elem::F32, per);
            run(|b| {
                let inp = AttnIn {
                    q: &qv,
                    r: &rv,
                    relp: &relp,
                    sink: &sv,
                    gate: Some(&gv),
                };
                attend::decode_with_chunk(kit(), b, &g, &pair.q8, &inp, pos0 + i, 1, 512, &o1_512)
                    .unwrap();
                attend::decode(kit(), b, &g, &pair.q8, &inp, pos0 + i, 1, &o1_adapt).unwrap();
            });
            solo_bytes_512.extend_from_slice(&read_bytes(&o1_512));
            solo_bytes_adapt.extend_from_slice(&read_bytes(&o1_adapt));
        }

        for rows in [1u32, 2, 8, 16] {
            let (qv, rv, sv, gv) = slice_query(&qp, &g, 0, rows);
            let o_q8_512 = zeros(Elem::F32, rows as usize * per);
            let o_f32_512 = zeros(Elem::F32, rows as usize * per);
            let o_q8_adapt = zeros(Elem::F32, rows as usize * per);
            let o_f32_adapt = zeros(Elem::F32, rows as usize * per);
            run(|b| {
                let inp = AttnIn {
                    q: &qv,
                    r: &rv,
                    relp: &relp,
                    sink: &sv,
                    gate: Some(&gv),
                };
                attend::decode_with_chunk(kit(), b, &g, &pair.q8, &inp, pos0, rows, 512, &o_q8_512)
                    .unwrap();
                attend::decode_with_chunk(
                    kit(),
                    b,
                    &g,
                    &pair.f32_ref,
                    &inp,
                    pos0,
                    rows,
                    512,
                    &o_f32_512,
                )
                .unwrap();
                attend::decode(kit(), b, &g, &pair.q8, &inp, pos0, rows, &o_q8_adapt).unwrap();
                attend::decode(kit(), b, &g, &pair.f32_ref, &inp, pos0, rows, &o_f32_adapt)
                    .unwrap();
            });
            let q8_512_b = read_bytes(&o_q8_512);
            let q8_adapt_b = read_bytes(&o_q8_adapt);
            if qg == 128 && kit().has_nax() {
                let err_512 = rel_rms(&read_f32(&o_q8_512), &f64s(&read_f32(&o_f32_512)));
                assert!(
                    err_512 <= 1e-6,
                    "deep pos0={pos0} QG={qg} rows={rows} chunk=512: NAX2 Q8 vs F32 rel_rms={err_512:e}"
                );
                let err_adapt = rel_rms(&read_f32(&o_q8_adapt), &f64s(&read_f32(&o_f32_adapt)));
                assert!(
                    err_adapt <= 1e-6,
                    "deep pos0={pos0} QG={qg} rows={rows} adaptive: NAX2 Q8 vs F32 rel_rms={err_adapt:e}"
                );
            } else {
                assert_eq!(
                    q8_512_b,
                    read_bytes(&o_f32_512),
                    "deep pos0={pos0} QG={qg} rows={rows} chunk=512: Q8 must be 0-ULP vs F32"
                );
                assert_eq!(
                    q8_adapt_b,
                    read_bytes(&o_f32_adapt),
                    "deep pos0={pos0} QG={qg} rows={rows} adaptive: Q8 must be 0-ULP vs F32"
                );
            }
            assert_eq!(
                q8_512_b,
                solo_bytes_512[..rows as usize * per_bytes],
                "deep pos0={pos0} QG={qg} rows={rows} chunk=512: Q8({rows}) must be 0-ULP vs decode(1)"
            );
            assert_eq!(
                q8_adapt_b,
                solo_bytes_adapt[..rows as usize * per_bytes],
                "deep pos0={pos0} QG={qg} rows={rows} adaptive: Q8({rows}) must be 0-ULP vs decode(1)"
            );
            let err_cross = rel_rms(&read_f32(&o_q8_adapt), &f64s(&read_f32(&o_q8_512)));
            assert!(
                err_cross <= 2e-5,
                "deep pos0={pos0} QG={qg} rows={rows}: adaptive chunk=1024 vs chunk=512 rel_rms={err_cross:e}"
            );
        }

        // 2. Aligned 2-region deep prefix (P = 32_768 -> nch_a = 64, tail = 517 -> nch_b = 2,
        //    both in chunk = 512 tier, exercising PART_FOLD NSG=8) must be 0-ULP vs chunk = 512
        //    monolithic decode AND match default adaptive decode within rel_rms <= 2e-5.
        let w = (g.hkv * g.hd) as usize;
        let sc_per = w / qg as usize;
        let priv_rows = (total - prefix_len) as usize;
        let priv_q8 = KvSrc {
            k: upload_u8(&pair.k_codes[prefix_len as usize * w..]),
            v: upload_u8(&pair.v_codes[prefix_len as usize * w..]),
            cap: priv_rows as u32,
            origin: prefix_len,
            scales: Some(Q8Scales {
                k: upload(Elem::F32, &pair.k_scales[prefix_len as usize * sc_per..]),
                v: upload(Elem::F32, &pair.v_scales[prefix_len as usize * sc_per..]),
                group: qg,
            }),
        };
        let (qv, rv, sv, gv) = slice_query(&qp, &g, 0, 8);
        let o_2r = zeros(Elem::F32, 8 * per);
        run(|b| {
            let inp = AttnIn {
                q: &qv,
                r: &rv,
                relp: &relp,
                sink: &sv,
                gate: Some(&gv),
            };
            attend::decode_2region(
                kit(),
                b,
                &g,
                &pair.q8,
                prefix_len,
                &priv_q8,
                &inp,
                pos0,
                8,
                &o_2r,
            )
            .unwrap();
        });
        assert_eq!(
            read_bytes(&o_2r),
            solo_bytes_512[..8 * per_bytes],
            "deep pos0={pos0} P={prefix_len} QG={qg}: 2-region NSG=8 fold must be 0-ULP vs chunk=512 decode(1)"
        );
        let adapt_8 = gpu_rt::elem::host::decode_f32(Elem::F32, &solo_bytes_adapt[..8 * per_bytes]);
        let err_2r_adapt = rel_rms(&read_f32(&o_2r), &f64s(&adapt_8));
        assert!(
            err_2r_adapt <= 2e-5,
            "deep pos0={pos0} P={prefix_len} QG={qg}: 2-region vs adaptive decode rel_rms={err_2r_adapt:e}"
        );
    }
}

/// Verifies `NAX2_PART_Q8` + `NAX2_PART_Q8_TREE` (`QG = 128`, `window = 0`) under extreme scale
/// magnitudes (`1e-6`, `1e+4`, and mixed `1e-6`/`1e+4`/zero across tiles within and across chunks),
/// testing strict `0-ULP` row & tree invariance across `rows ∈ {1, 2, 4, 7, 8, 15, 16}`, zero
/// `NaN`/`Inf`, and tight parity vs the CPU `f64` oracle and `DecodeSimd` (`F32` dequant).
#[test]
fn q8_nax2_extreme_scales_and_tree_zero_ulp_and_oracle_parity() {
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let relp_host = values(7709, (g.dr * g.rel_len) as usize, Elem::BF16, 0.25);
    let relp = upload(Elem::BF16, &relp_host);
    let relp_f64 = f64s(&relp_host);
    let w = (g.hkv * g.hd) as usize;
    let sc_per = g.hkv as usize; // QG = 128 == HD
    let per = (g.hq * g.hd) as usize;
    let per_bytes = per * 4;

    let pos0 = 520u32; // crosses chunk boundary 512 (exercises multi-chunk + combine)
    let total = pos0 + 16;
    let cap = total;

    // Uneven 16-node VerifyTree (3 leaves, max depth 12).
    let parents = [u32::MAX, 0, 1, 0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1];
    let tree = VerifyTree::from_parents(&parents).unwrap();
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
    let leaf1_nodes = [0usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];

    // 4 scale regimes:
    // - tiny_1e-6: both ksc and vsc ~ 1e-6 (tests half subnormal immunity via o_sc_row)
    // - huge_1e+4_v: normal ksc (smooth softmax) + vsc ~ 1e+4 (tests half overflow immunity)
    // - huge_1e+4_kv: ksc ~ 1e+4 + vsc ~ 1e+4 (sharp softmax + huge V)
    // - mixed_1e-6_1e+4_zero: alternating 64-key tiles of 0.0, 1e-6, 1e+4, 1e-6 (dynamic rescaling)
    #[derive(Clone, Copy)]
    enum Regime {
        Tiny1e6,
        HugeV1e4,
        HugeKv1e4,
        Mixed,
    }
    let regimes = [
        ("tiny_1e-6", Regime::Tiny1e6),
        ("huge_v_1e+4", Regime::HugeV1e4),
        ("huge_kv_1e+4", Regime::HugeKv1e4),
        ("mixed_0_1e-6_1e+4", Regime::Mixed),
    ];

    for (rname, regime) in regimes {
        let mut k_codes = vec![0u8; cap as usize * w];
        let mut v_codes = vec![0u8; cap as usize * w];
        let mut k_scales = vec![0.0f32; cap as usize * sc_per];
        let mut v_scales = vec![0.0f32; cap as usize * sc_per];
        let mut k_f32 = vec![0.0f32; cap as usize * w];
        let mut v_f32 = vec![0.0f32; cap as usize * w];
        let mut k_f64 = vec![vec![0.0f64; w]; total as usize];
        let mut v_f64 = vec![vec![0.0f64; w]; total as usize];

        for pos in 0..total as usize {
            let kc = make_i8_codes(99001 + pos as u64 * 2, w);
            let vc = make_i8_codes(99002 + pos as u64 * 2, w);
            let base_ks = make_scales(99101 + pos as u64 * 2, sc_per);
            let base_vs = make_scales(99102 + pos as u64 * 2, sc_per);
            k_codes[pos * w..(pos + 1) * w].copy_from_slice(&kc);
            v_codes[pos * w..(pos + 1) * w].copy_from_slice(&vc);
            for kh in 0..sc_per {
                let (ks, vs) = match regime {
                    Regime::Tiny1e6 => (base_ks[kh] * 1e-4, base_vs[kh] * 1e-4), // ~1e-6
                    Regime::HugeV1e4 => (base_ks[kh], base_vs[kh] * 1e+6),       // vsc ~ 1e+4
                    Regime::HugeKv1e4 => (base_ks[kh] * 1e+6, base_vs[kh] * 1e+6), // ~ 1e+4
                    Regime::Mixed => match (pos / 64) % 4 {
                        0 => (base_ks[kh] * 0.5, 0.0f32),              // zero vsc tile
                        1 => (base_ks[kh] * 1e-4, base_vs[kh] * 1e-4), // ~1e-6 tile
                        2 => (base_ks[kh], base_vs[kh] * 1e+6),        // ~1e+4 tile
                        _ => (base_ks[kh] * 1.5, base_vs[kh] * 1e-4),  // ~1e-6 after 1e+4
                    },
                };
                k_scales[pos * sc_per + kh] = ks;
                v_scales[pos * sc_per + kh] = vs;
                for d in 0..128 {
                    let e = kh * 128 + d;
                    let kf = f32::from(kc[e] as i8) * ks;
                    let vf = f32::from(vc[e] as i8) * vs;
                    k_f32[pos * w + e] = kf;
                    v_f32[pos * w + e] = vf;
                    k_f64[pos][e] = f64::from(kf);
                    v_f64[pos][e] = f64::from(vf);
                }
            }
        }
        let src_q8 = KvSrc {
            k: upload_u8(&k_codes),
            v: upload_u8(&v_codes),
            cap,
            origin: 0,
            scales: Some(Q8Scales {
                k: upload(Elem::F32, &k_scales),
                v: upload(Elem::F32, &v_scales),
                group: 128,
            }),
        };
        let src_f32 = KvSrc {
            k: upload(Elem::F32, &k_f32),
            v: upload(Elem::F32, &v_f32),
            cap,
            origin: 0,
            scales: None,
        };

        for q_elem in [Elem::F32, Elem::F16] {
            let qp = make_queries(
                &g,
                16,
                q_elem,
                7800 + if q_elem == Elem::F16 { 100 } else { 0 },
            );

            // 1-at-a-time baseline for strict 0-ULP invariance check.
            let mut solo = Vec::with_capacity(16 * per_bytes);
            for i in 0..16u32 {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, i, 1);
                let o1 = zeros(Elem::F32, per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode(kit(), b, &g, &src_q8, &inp, pos0 + i, 1, &o1).unwrap();
                });
                solo.extend_from_slice(&read_bytes(&o1));
            }

            // Plain decode across rows ∈ {1, 2, 4, 7, 8, 15, 16}.
            for rows in [1u32, 2, 4, 7, 8, 15, 16] {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, 0, rows);
                let o_q8 = zeros(Elem::F32, rows as usize * per);
                let o_f32 = zeros(Elem::F32, rows as usize * per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode(kit(), b, &g, &src_q8, &inp, pos0, rows, &o_q8).unwrap();
                    attend::decode(kit(), b, &g, &src_f32, &inp, pos0, rows, &o_f32).unwrap();
                });
                let q8_b = read_bytes(&o_q8);
                let q8_f = read_f32(&o_q8);
                assert!(
                    q8_f.iter().all(|v| v.is_finite()),
                    "{rname} q={q_elem:?} rows={rows}: non-finite output!"
                );
                assert_eq!(
                    q8_b,
                    solo[..rows as usize * per_bytes],
                    "{rname} q={q_elem:?} rows={rows}: NAX2_PART_Q8 must be 0-ULP vs decode(1)"
                );
                if rows == 16 {
                    let err_dsimd = rel_rms(&q8_f, &f64s(&read_f32(&o_f32)));
                    let want0 = twin_row(
                        &g,
                        pos0 as usize,
                        &f64s(&qp.q[..per]),
                        &f64s(&qp.r[..(g.hq * g.dr) as usize]),
                        &f64s(&qp.sink[..g.hq as usize]),
                        Some(&f64s(&qp.gate[..per])),
                        &relp_f64,
                        &k_f64[..=pos0 as usize],
                        &v_f64[..=pos0 as usize],
                    );
                    let err_oracle = rel_rms(&q8_f[..per], &want0);
                    eprintln!(
                        "extreme {rname:18} q={q_elem:?}: vs_dsimd={err_dsimd:.3e} vs_f64={err_oracle:.3e}"
                    );
                    let tol = if q_elem == Elem::F32 { 1e-6 } else { 5e-4 };
                    assert!(
                        err_dsimd <= tol,
                        "{rname} q={q_elem:?}: vs DecodeSimd rel_rms={err_dsimd:e} > {tol:e}"
                    );
                    assert!(
                        err_oracle <= tol.max(1e-5),
                        "{rname} q={q_elem:?}: vs f64 oracle rel_rms={err_oracle:e}"
                    );
                }
            }

            // Tree decode 0-ULP parity on F32 queries (and finite check on F16).
            let o_tree = zeros(Elem::F32, 16 * per);
            let o_tree_f32 = zeros(Elem::F32, 16 * per);
            run(|b| {
                let inp = AttnIn {
                    q: &qp.q_v,
                    r: &qp.r_v,
                    relp: &relp,
                    sink: &qp.sink_v,
                    gate: Some(&qp.gate_v),
                };
                attend::decode_tree(kit(), b, &g, &src_q8, &inp, pos0, 16, &tr, &o_tree).unwrap();
                attend::decode_tree(kit(), b, &g, &src_f32, &inp, pos0, 16, &tr, &o_tree_f32)
                    .unwrap();
            });
            let tree_b = read_bytes(&o_tree);
            let tree_f = read_f32(&o_tree);
            assert!(
                tree_f.iter().all(|v| v.is_finite()),
                "{rname} q={q_elem:?} tree: non-finite output!"
            );
            let err_tr = rel_rms(&tree_f, &f64s(&read_f32(&o_tree_f32)));
            let tol = if q_elem == Elem::F32 { 1e-6 } else { 5e-4 };
            assert!(
                err_tr <= tol,
                "{rname} q={q_elem:?} tree vs DecodeSimd rel_rms={err_tr:e} > {tol:e}"
            );

            // Contiguous leaf-1 branch must match tree output at strict 0-ULP for every depth!
            let mut b1_kc = k_codes.clone();
            let mut b1_vc = v_codes.clone();
            let mut b1_ks = k_scales.clone();
            let mut b1_vs = v_scales.clone();
            for (d, &nid) in leaf1_nodes.iter().enumerate() {
                let src_slot = pos0 as usize + nid;
                let dst_slot = pos0 as usize + d;
                b1_kc[dst_slot * w..(dst_slot + 1) * w]
                    .copy_from_slice(&k_codes[src_slot * w..(src_slot + 1) * w]);
                b1_vc[dst_slot * w..(dst_slot + 1) * w]
                    .copy_from_slice(&v_codes[src_slot * w..(src_slot + 1) * w]);
                b1_ks[dst_slot * sc_per..(dst_slot + 1) * sc_per]
                    .copy_from_slice(&k_scales[src_slot * sc_per..(src_slot + 1) * sc_per]);
                b1_vs[dst_slot * sc_per..(dst_slot + 1) * sc_per]
                    .copy_from_slice(&v_scales[src_slot * sc_per..(src_slot + 1) * sc_per]);
            }
            let b1_src = KvSrc {
                k: upload_u8(&b1_kc),
                v: upload_u8(&b1_vc),
                cap,
                origin: 0,
                scales: Some(Q8Scales {
                    k: upload(Elem::F32, &b1_ks),
                    v: upload(Elem::F32, &b1_vs),
                    group: 128,
                }),
            };
            for (d, &nid) in leaf1_nodes.iter().enumerate() {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, nid as u32, 1);
                let o1 = zeros(Elem::F32, per);
                run(|b| {
                    let inp = AttnIn {
                        q: &qv,
                        r: &rv,
                        relp: &relp,
                        sink: &sv,
                        gate: Some(&gv),
                    };
                    attend::decode(kit(), b, &g, &b1_src, &inp, pos0 + d as u32, 1, &o1).unwrap();
                });
                assert_eq!(
                    &tree_b[nid * per_bytes..(nid + 1) * per_bytes],
                    read_bytes(&o1).as_slice(),
                    "{rname} q={q_elem:?} node {nid} (depth {d}): NAX2 tree must be 0-ULP vs decode(1)"
                );
            }
        }
    }
}

/// Synthetic `4K / 32K / 131K / 450K` Inkling 2 Mini Q8 KV decode bandwidth microbenchmark (`hq=24,
/// hkv=8, hd=128, window=0`). Run ONLY on a quiet machine (no active model or parallel compile):
/// `cargo test -p model-inkling2 --release --test q8_deep_attn q8_deep_ctx_128k_450k_microbench -- --ignored --nocapture`
#[test]
#[ignore]
fn q8_deep_ctx_128k_450k_microbench() {
    let g = Geometry::inkling2_mini(false);
    let max_ctx = 450_560u32;
    let cap = max_ctx + 16;
    let w = (g.hkv * g.hd) as usize;
    let k_codes = make_i8_codes(1001, cap as usize * w);
    let v_codes = make_i8_codes(1002, cap as usize * w);
    let ks_buf = upload_u8(&k_codes);
    let vs_buf = upload_u8(&v_codes);
    let relp = upload(
        Elem::BF16,
        &values(1003, (g.dr * g.rel_len) as usize, Elem::BF16, 0.25),
    );
    let qp = make_queries(&g, 16, Elem::F16, 1004);
    let per = (g.hq * g.hd) as usize;
    let visits = 8usize;

    eprintln!(
        "\n=== Q8 Deep-Context Decode Attention Microbench (hq={}, hkv={}, hd={}, ATTN_CHUNK={}, has_nax={}) ===",
        g.hq,
        g.hkv,
        g.hd,
        attend::chunk_for_store(0, true),
        kit().has_nax()
    );

    for (qg, ctxs) in [
        (128u32, &[4_096u32, 32_768, 131_072, 450_560][..]),
        (32u32, &[131_072u32, 450_560][..]),
    ] {
        let sc_per = w / qg as usize;
        let k_sc = upload(
            Elem::F32,
            &make_scales(2001 + u64::from(qg), cap as usize * sc_per),
        );
        let v_sc = upload(
            Elem::F32,
            &make_scales(2002 + u64::from(qg), cap as usize * sc_per),
        );
        let src = KvSrc {
            k: ks_buf.clone(),
            v: vs_buf.clone(),
            cap,
            origin: 0,
            scales: Some(Q8Scales {
                k: k_sc,
                v: v_sc,
                group: qg,
            }),
        };

        for &ctx in ctxs {
            for rows in [1u32, 8, 16] {
                let (qv, rv, sv, gv) = slice_query(&qp, &g, 0, rows);
                let out = zeros(Elem::BF16, rows as usize * per);
                let inp = AttnIn {
                    q: &qv,
                    r: &rv,
                    relp: &relp,
                    sink: &sv,
                    gate: Some(&gv),
                };
                // Warmup (pipeline compile + GPU clock/cache settle)
                for _ in 0..3 {
                    run(|b| {
                        for _ in 0..visits {
                            attend::decode(kit(), b, &g, &src, &inp, ctx, rows, &out).unwrap();
                        }
                    });
                }

                // Measure 8 full-attention passes per round (matching Inkling 2 Mini)
                let iters = 7usize;
                let mut times_ms = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    run(|b| {
                        for _ in 0..visits {
                            attend::decode(kit(), b, &g, &src, &inp, ctx, rows, &out).unwrap();
                        }
                    });
                    times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med_8v_ms = times_ms[iters / 2];
                let bytes_per_key = 2 * w + 2 * sc_per * 4;
                let total_bytes = (ctx as f64 + rows as f64) * bytes_per_key as f64 * visits as f64;
                let gbps = total_bytes / (med_8v_ms * 1e6);
                eprintln!(
                    "QG={qg:3} ctx={ctx:6} rows={rows:2}: 8-visit={med_8v_ms:6.2} ms ({:5.2} ms/visit) | {:6.1} GB/s ({:.2} GB/8v)",
                    med_8v_ms / visits as f64,
                    gbps,
                    total_bytes / 1e9,
                );
            }
        }
    }
}

/// Verifies `small::qr_clip_to_f16` is 0-ULP bit-identical to `small::qr_clip` + IEEE F16 rounding
/// on `q_out` and bit-identical on `r` (with and without `tau`).
#[test]
fn qr_clip_to_f16_matches_f32_rounded_zero_ulp() {
    let rows = 16u32;
    let hq = 24u32;
    let hd = 128u32;
    let dr = 16u32;
    let q_init = values(5101, (rows * hq * hd) as usize, Elem::F32, 2.5);
    let r_init = values(5102, (rows * hq * dr) as usize, Elem::F32, 2.0);
    let q_sc = upload(
        Elem::BF16,
        &values(5103, (hq * hd) as usize, Elem::BF16, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let r_sc = upload(
        Elem::BF16,
        &values(5104, (hq * dr) as usize, Elem::BF16, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let tau_v = upload(
        Elem::F32,
        &values(5105, rows as usize, Elem::F32, 0.2)
            .into_iter()
            .map(|v| v + 1.15)
            .collect::<Vec<_>>(),
    );

    for use_tau in [false, true] {
        let q_ref = upload(Elem::F32, &q_init);
        let r_ref = upload(Elem::F32, &r_init);
        let q_src = upload(Elem::F32, &q_init);
        let r_got = upload(Elem::F32, &r_init);
        let q_f16 = zeros(Elem::F16, q_init.len());
        let tau = use_tau.then_some(&tau_v);
        run(|b| {
            small::qr_clip(
                kit(),
                b,
                &q_ref,
                &r_ref,
                &q_sc,
                &r_sc,
                tau,
                rows,
                hq,
                hd,
                dr,
                22.627,
                8.0,
            )
            .unwrap();
            small::qr_clip_to_f16(
                kit(),
                b,
                &q_src,
                &r_got,
                &q_sc,
                &r_sc,
                tau,
                rows,
                hq,
                hd,
                dr,
                22.627,
                8.0,
                &q_f16,
            )
            .unwrap();
        });
        let want_q_f16 = host::encode_f32(Elem::F16, &read_f32(&q_ref));
        assert_eq!(
            read_bytes(&q_f16),
            want_q_f16,
            "use_tau={use_tau}: qr_clip_to_f16 q_out must be 0-ULP vs F32 qr_clip rounded to F16"
        );
        assert_eq!(
            read_bytes(&r_got),
            read_bytes(&r_ref),
            "use_tau={use_tau}: qr_clip_to_f16 r must be 0-ULP vs qr_clip"
        );
    }
}

/// Verifies `NAX2_PREFILL_Q8_INT8` + `NAX2_KVPACK_Q8_RAW` (`QG = 128`, native `int8_t` MMAs) for
/// both `Elem::F16` Q (`Q_SPLIT = false`) and `Elem::F32` Q (`Q_SPLIT = true`) across:
/// - single-slab prefill (including mixed extreme scales `1e-6`/`1e+4`/`0`),
/// - multi-slab prefill crossing `NAX2_SLAB_KEYS = 4096`,
/// - 2-region shared-prefix prefill (`prefill_2region`) crossing both `shared_len` and `4096`,
///   against `DecodeSimd` (`F32` dequant) and the CPU `f64` oracle (`twin_row`).
#[test]
fn q8_nax2_int8_prefill_parity_and_2region() {
    let g = Geometry {
        hq: 6,
        hkv: 2,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let relp_host = values(8801, (g.dr * g.rel_len) as usize, Elem::BF16, 0.25);
    let relp = upload(Elem::BF16, &relp_host);
    let relp_f64 = f64s(&relp_host);
    let w = (g.hkv * g.hd) as usize;
    let sc_per = g.hkv as usize;
    let per = (g.hq * g.hd) as usize;

    // 4160 keys (> 4096 slab boundary) with varied & extreme scales across 64-key tiles.
    let total = 4_160u32;
    let mut k_codes = vec![0u8; total as usize * w];
    let mut v_codes = vec![0u8; total as usize * w];
    let mut k_scales = vec![0.0f32; total as usize * sc_per];
    let mut v_scales = vec![0.0f32; total as usize * sc_per];
    let mut k_f32 = vec![0.0f32; total as usize * w];
    let mut v_f32 = vec![0.0f32; total as usize * w];
    let mut k_f64 = vec![vec![0.0f64; w]; total as usize];
    let mut v_f64 = vec![vec![0.0f64; w]; total as usize];

    for pos in 0..total as usize {
        let kc = make_i8_codes(88101 + pos as u64 * 2, w);
        let vc = make_i8_codes(88102 + pos as u64 * 2, w);
        let bks = make_scales(88201 + pos as u64 * 2, sc_per);
        let bvs = make_scales(88202 + pos as u64 * 2, sc_per);
        k_codes[pos * w..(pos + 1) * w].copy_from_slice(&kc);
        v_codes[pos * w..(pos + 1) * w].copy_from_slice(&vc);
        for kh in 0..sc_per {
            let (ks, vs) = match (pos / 64) % 5 {
                0 => (bks[kh] * 0.5, 0.0f32),
                1 => (bks[kh] * 1e-4, bvs[kh] * 1e-4),
                2 => (bks[kh], bvs[kh] * 1e+4),
                3 => (bks[kh] * 1.2, bvs[kh]),
                _ => (bks[kh] * 0.8, bvs[kh] * 1e-3),
            };
            k_scales[pos * sc_per + kh] = ks;
            v_scales[pos * sc_per + kh] = vs;
            for d in 0..128 {
                let e = kh * 128 + d;
                let kf = f32::from(kc[e] as i8) * ks;
                let vf = f32::from(vc[e] as i8) * vs;
                k_f32[pos * w + e] = kf;
                v_f32[pos * w + e] = vf;
                k_f64[pos][e] = f64::from(kf);
                v_f64[pos][e] = f64::from(vf);
            }
        }
    }
    let mono_q8 = KvSrc {
        k: upload_u8(&k_codes),
        v: upload_u8(&v_codes),
        cap: total,
        origin: 0,
        scales: Some(Q8Scales {
            k: upload(Elem::F32, &k_scales),
            v: upload(Elem::F32, &v_scales),
            group: 128,
        }),
    };
    let mono_f32 = KvSrc {
        k: upload(Elem::F32, &k_f32),
        v: upload(Elem::F32, &v_f32),
        cap: total,
        origin: 0,
        scales: None,
    };

    for q_elem in [Elem::F32, Elem::F16] {
        let tol = if q_elem == Elem::F32 { 1e-6 } else { 2e-3 };
        for (label, pos0, rows) in [
            ("single_slab", 256u32, 64u32),
            ("multi_slab_4096", 4_064u32, 96u32),
        ] {
            let qp = make_queries(
                &g,
                rows,
                q_elem,
                8900 + u64::from(pos0) + if q_elem == Elem::F16 { 50 } else { 0 },
            );
            let out_pf = zeros(Elem::F32, rows as usize * per);
            let out_f32_pf = zeros(Elem::F32, rows as usize * per);
            run(|b| {
                let inp = AttnIn {
                    q: &qp.q_v,
                    r: &qp.r_v,
                    relp: &relp,
                    sink: &qp.sink_v,
                    gate: Some(&qp.gate_v),
                };
                attend::prefill(kit(), b, &g, &mono_q8, &inp, pos0, rows, &out_pf).unwrap();
                attend::prefill(kit(), b, &g, &mono_f32, &inp, pos0, rows, &out_f32_pf).unwrap();
            });
            let pf = read_f32(&out_pf);
            let f32_pf = read_f32(&out_f32_pf);
            assert!(
                pf.iter().all(|v| v.is_finite()),
                "{label} q={q_elem:?}: non-finite output"
            );
            let vs_f32 = rel_rms(&pf, &f64s(&f32_pf));
            assert!(
                vs_f32 <= tol,
                "{label} q={q_elem:?}: NAX2_PREFILL_Q8_INT8 vs F32 prefill rel_rms={vs_f32:e} > {tol:e}"
            );

            for i in [0usize, rows as usize / 2, rows as usize - 1] {
                let p = pos0 as usize + i;
                let want = twin_row(
                    &g,
                    p,
                    &f64s(&qp.q[i * per..(i + 1) * per]),
                    &f64s(&qp.r[i * (g.hq * g.dr) as usize..(i + 1) * (g.hq * g.dr) as usize]),
                    &f64s(&qp.sink[i * g.hq as usize..(i + 1) * g.hq as usize]),
                    Some(&f64s(&qp.gate[i * per..(i + 1) * per])),
                    &relp_f64,
                    &k_f64[..=p],
                    &v_f64[..=p],
                );
                let err = rel_rms(&pf[i * per..(i + 1) * per], &want);
                assert!(
                    err <= tol,
                    "{label} q={q_elem:?} row {i}: vs f64 oracle rel_rms={err:e} > {tol:e}"
                );
            }

            // 2-region shared-prefix prefill parity vs monolithic prefill & f64 oracle.
            if pos0 == 4_064 {
                for (shared_len, p0_2r, rows_2r, pf_off) in [
                    (2_048u32, 4_064u32, 96u32, 0usize),
                    (4_000, 4_064, 96, 0),
                    (4_096, 4_096, 64, 32),
                ] {
                    let priv_rows = (total - shared_len) as usize;
                    let priv_q8 = KvSrc {
                        k: upload_u8(&k_codes[shared_len as usize * w..]),
                        v: upload_u8(&v_codes[shared_len as usize * w..]),
                        cap: priv_rows as u32,
                        origin: shared_len,
                        scales: Some(Q8Scales {
                            k: upload(Elem::F32, &k_scales[shared_len as usize * sc_per..]),
                            v: upload(Elem::F32, &v_scales[shared_len as usize * sc_per..]),
                            group: 128,
                        }),
                    };
                    let (q2r, r2r, s2r, g2r) = slice_query(&qp, &g, pf_off as u32, rows_2r);
                    let out_2r = zeros(Elem::F32, rows_2r as usize * per);
                    run(|b| {
                        let inp = AttnIn {
                            q: &q2r,
                            r: &r2r,
                            relp: &relp,
                            sink: &s2r,
                            gate: Some(&g2r),
                        };
                        attend::prefill_2region(
                            kit(),
                            b,
                            &g,
                            &mono_q8,
                            shared_len,
                            &priv_q8,
                            &inp,
                            p0_2r,
                            rows_2r,
                            &out_2r,
                        )
                        .unwrap();
                    });
                    let got_2r = read_f32(&out_2r);
                    let pf_slice = &pf[pf_off * per..(pf_off + rows_2r as usize) * per];
                    let vs_mono = rel_rms(&got_2r, &f64s(pf_slice));
                    assert!(
                        vs_mono <= tol,
                        "2region shared={shared_len} p0={p0_2r} q={q_elem:?}: vs mono rel_rms={vs_mono:e}"
                    );
                }
            }
        }
    }
}

/// Verifies strict `0-ULP` (`to_bits()` identical!) chunk-split invariance (`rows=512` vs `256+256`)
/// for `NAX2_PREFILL_Q8_INT8` across `F16` Q (`Q_SPLIT=false`) and `F32` Q (`Q_SPLIT=true`),
/// single-slab, slab-crossing (`3840..4352` across `4096`), multi-slab (`4096..4608`), and both
/// full (`window=0`) and sliding (`window=1024`) geometries.
#[test]
fn q8_nax2_int8_prefill_chunk_split_zero_ulp() {
    let rel_len = 1024u32;
    let dr = 16u32;
    let relp = upload(
        Elem::BF16,
        &values(9101, (dr * rel_len) as usize, Elem::BF16, 0.25),
    );
    let total = 4_608u32;

    for window in [0u32, 1024] {
        let g = Geometry {
            hq: 6,
            hkv: 2,
            hd: 128,
            dr,
            rel_len,
            window,
            scale: (1.0 / 128f64.sqrt()) as f32,
        };
        let pair = build_q8_and_f32_kv(&g, total, total, 0, 128, 9200 + u64::from(window), false);
        let per = (g.hq * g.hd) as usize;

        for q_elem in [Elem::F16, Elem::F32] {
            for pos0 in [512u32, 3_840, 4_096] {
                let rows = 512u32;
                let qp = make_queries(
                    &g,
                    rows,
                    q_elem,
                    9300 + u64::from(window)
                        + u64::from(pos0)
                        + if q_elem == Elem::F16 { 1 } else { 0 },
                );
                let out_512 = zeros(Elem::BF16, rows as usize * per);
                let out_256_a = zeros(Elem::BF16, 256 * per);
                let out_256_b = zeros(Elem::BF16, 256 * per);
                run(|b| {
                    let inp_512 = AttnIn {
                        q: &qp.q_v,
                        r: &qp.r_v,
                        relp: &relp,
                        sink: &qp.sink_v,
                        gate: Some(&qp.gate_v),
                    };
                    attend::prefill(kit(), b, &g, &pair.q8, &inp_512, pos0, 512, &out_512).unwrap();

                    let (qa, ra, sa, ga) = slice_query(&qp, &g, 0, 256);
                    let inp_a = AttnIn {
                        q: &qa,
                        r: &ra,
                        relp: &relp,
                        sink: &sa,
                        gate: Some(&ga),
                    };
                    attend::prefill(kit(), b, &g, &pair.q8, &inp_a, pos0, 256, &out_256_a).unwrap();

                    let (qb, rb, sb, gb) = slice_query(&qp, &g, 256, 256);
                    let inp_b = AttnIn {
                        q: &qb,
                        r: &rb,
                        relp: &relp,
                        sink: &sb,
                        gate: Some(&gb),
                    };
                    attend::prefill(kit(), b, &g, &pair.q8, &inp_b, pos0 + 256, 256, &out_256_b)
                        .unwrap();
                });
                let mono = read_bytes(&out_512);
                let mut split = read_bytes(&out_256_a);
                split.extend_from_slice(&read_bytes(&out_256_b));
                assert_eq!(
                    mono, split,
                    "window={window} q={q_elem:?} pos0={pos0}: NAX2_PREFILL_Q8_INT8 512 vs 256+256 must be 0-ULP"
                );
            }
        }
    }
}

/// Synthetic `16K / 196K` Inkling 2 Mini Q8 KV prefill microbenchmark (`hq=24, hkv=8, hd=128,
/// window=0`, `F16` Q, `BF16` Out). Run ONLY on a quiet machine:
/// `cargo test -p model-inkling2 --release --test q8_deep_attn q8_prefill_16k_196k_microbench -- --ignored --nocapture`
#[test]
#[ignore]
fn q8_prefill_16k_196k_microbench() {
    let g = Geometry::inkling2_mini(false);
    let max_ctx = 196_608u32;
    let rows = 4_096u32;
    let cap = max_ctx + rows;
    let w = (g.hkv * g.hd) as usize;
    let sc_per = w / 128;
    let ks_buf = upload_u8(&make_i8_codes(3001, cap as usize * w));
    let vs_buf = upload_u8(&make_i8_codes(3002, cap as usize * w));
    let k_sc = upload(Elem::F32, &make_scales(3003, cap as usize * sc_per));
    let v_sc = upload(Elem::F32, &make_scales(3004, cap as usize * sc_per));
    let relp = upload(
        Elem::BF16,
        &values(3005, (g.dr * g.rel_len) as usize, Elem::BF16, 0.25),
    );
    let qp = make_queries(&g, rows, Elem::F16, 3006);
    let out = zeros(Elem::BF16, rows as usize * (g.hq * g.hd) as usize);
    let src = KvSrc {
        k: ks_buf,
        v: vs_buf,
        cap,
        origin: 0,
        scales: Some(Q8Scales {
            k: k_sc,
            v: v_sc,
            group: 128,
        }),
    };
    let inp = AttnIn {
        q: &qp.q_v,
        r: &qp.r_v,
        relp: &relp,
        sink: &qp.sink_v,
        gate: Some(&qp.gate_v),
    };
    let visits = 8usize;
    let tn_cfg = std::env::var("IK_PREFILL_Q8_TN").unwrap_or_else(|_| "64".into());
    eprintln!(
        "\n=== Q8 Native-int8 Prefill Microbench (hq={}, hkv={}, hd={}, rows={}, TN={}, has_nax={}) ===",
        g.hq,
        g.hkv,
        g.hd,
        rows,
        tn_cfg,
        kit().has_nax()
    );
    for pos0 in [12_288u32, 192_512] {
        // Warmup
        run(|b| {
            attend::prefill(kit(), b, &g, &src, &inp, pos0, rows, &out).unwrap();
        });
        let iters = 3usize;
        let mut times_ms = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            run(|b| {
                for _ in 0..visits {
                    attend::prefill(kit(), b, &g, &src, &inp, pos0, rows, &out).unwrap();
                }
            });
            times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_8v_ms = times_ms[iters / 2];
        let avg_keys = f64::from(pos0) + f64::from(rows) * 0.5;
        let flops_8v =
            visits as f64 * 4.0 * f64::from(g.hq) * f64::from(g.hd) * f64::from(rows) * avg_keys;
        let tflops = flops_8v / (med_8v_ms * 1e9);
        eprintln!(
            "ctx={:6}K pos0={pos0:6} rows={rows}: 8-visit={med_8v_ms:7.2} ms ({:6.2} ms/visit) | {:5.2} TFLOP/s",
            (pos0 + rows) / 1024,
            med_8v_ms / visits as f64,
            tflops
        );
    }
}
