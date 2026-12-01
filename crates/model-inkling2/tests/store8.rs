//! : the 8-bit store's write-before-read rule (EI-D9). Rows put into an 8-bit full visit and attended
//! there give the bytes of the same attention over an F32 store holding exactly the values the codes stand for: so
//! every row, itself included, read the stored 8-bit form of its own K and V, in decode steps of 1–8 rows and in
//! prefill; and not the values before quantization (the same attention on those differs).

#![cfg(target_os = "macos")]

mod gpu;

use gpu::*;
use gpu_rt::{Backend, BufKind, Elem, View};
use model_inkling2::attend::{self, AttnIn, Geometry, KvSrc};
use model_inkling2::small::{self, Conv};
use model_inkling2::store::{Store, StoreSpec, Tail};
use model_inkling2::store8;

const HID: u32 = 32;

/// One full visit of `hkv` key heads of `hd`.
fn spec(hkv: u32, hd: u32) -> StoreSpec {
    StoreSpec {
        full: vec![true],
        kv_width: hkv * hd,
        hidden: HID,
        conv_k: 4,
        window: 16,
        spare: 8,
        capacity: 64,
        elem: Elem::U8,
    }
}

fn geo(hkv: u32, hd: u32) -> Geometry {
    Geometry {
        hq: 3 * hkv,
        hkv,
        hd,
        dr: 4,
        rel_len: 24,
        window: 0,
        scale: (1.0 / f64::from(hd).sqrt()) as f32,
    }
}

/// Puts rows `p0 .. p0 + n` of K and V (seeded by position), attends them, and returns (attention out, k, v) bytes.
fn step(s: &mut Store<B>, g: &Geometry, n: u32, prefill: bool) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
    let w = (g.hkv * g.hd) as usize;
    let p0 = if prefill {
        s.begin_prefill(n).unwrap()
    } else {
        s.begin_step(n).unwrap()
    };
    let per = |what: u64, width: usize, scale: f32| -> Vec<f32> {
        (p0..p0 + n)
            .flat_map(|p| values(u64::from(p) * 16 + what, width, Elem::F32, scale))
            .collect()
    };
    let kv = per(1, w, 1.5);
    let vv = per(2, w, 1.0);
    let k = upload(Elem::F32, &kv);
    let v = upload(Elem::F32, &vv);
    let q = upload(Elem::F32, &per(3, (g.hq * g.hd) as usize, 1.0));
    let r = upload(Elem::F32, &per(4, (g.hq * g.dr) as usize, 1.0));
    let sink = upload(Elem::F32, &per(5, g.hq as usize, 1.0));
    let relp = upload(
        Elem::F32,
        &values(6, (g.dr * g.rel_len) as usize, Elem::F32, 0.3),
    );
    let o = zeros(Elem::F32, (n * g.hq * g.hd) as usize);
    let x = upload(Elem::F32, &per(7, HID as usize, 1.0));
    let xo = zeros(Elem::F32, (n * HID) as usize);
    let cw = upload(Elem::F32, &values(8, (HID * 4) as usize, Elem::F32, 0.4));
    run(|b| {
        let src = s.put(kit(), b, 0, &k, &v).unwrap();
        assert!(src.scales.is_some(), "a full visit of a U8 store is 8-bit");
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: None,
        };
        if prefill {
            attend::prefill(kit(), b, g, &src, &inp, p0, n, &o).unwrap();
        } else {
            attend::decode(kit(), b, g, &src, &inp, p0, n, &o).unwrap();
        }
        // Every tail once, so the commit has its staged inputs.
        for t in Tail::ALL {
            let c = s.spec().tail_width(t);
            let xi = if c == HID {
                x.clone()
            } else {
                upload(Elem::F32, &per(9 + t as u64, c as usize, 1.0))
            };
            let out = zeros(Elem::F32, (n * c) as usize);
            let w = if c == HID {
                cw.clone()
            } else {
                upload(Elem::F32, &values(20, (c * 4) as usize, Elem::F32, 0.4))
            };
            s.conv(
                kit(),
                b,
                0,
                t,
                Conv::Static { w: &w },
                &xi,
                if c == HID { &xo } else { &out },
            )
            .unwrap();
        }
    });
    run(|b| s.commit(kit(), b, n).unwrap());
    (read_bytes(&o), kv, vv)
}

/// The same attention for rows `p0 .. p0 + n` over a float store of `kv_elem` holding `k`, `v` (`[len][w]`).
#[allow(clippy::too_many_arguments)]
fn attend_float(
    kv_elem: Elem,
    g: &Geometry,
    k: &[f32],
    v: &[f32],
    cap: u32,
    p0: u32,
    n: u32,
    prefill: bool,
) -> Vec<u8> {
    let per = |what: u64, width: usize, scale: f32| -> Vec<f32> {
        (p0..p0 + n)
            .flat_map(|p| values(u64::from(p) * 16 + what, width, Elem::F32, scale))
            .collect()
    };
    let w = (g.hkv * g.hd) as usize;
    let mut kf = k.to_vec();
    let mut vf = v.to_vec();
    kf.resize(cap as usize * w, 0.0);
    vf.resize(cap as usize * w, 0.0);
    let src = KvSrc {
        k: upload(kv_elem, &kf),
        v: upload(kv_elem, &vf),
        cap,
        origin: 0,
        scales: None,
    };
    let q = upload(Elem::F32, &per(3, (g.hq * g.hd) as usize, 1.0));
    let r = upload(Elem::F32, &per(4, (g.hq * g.dr) as usize, 1.0));
    let sink = upload(Elem::F32, &per(5, g.hq as usize, 1.0));
    let relp = upload(
        Elem::F32,
        &values(6, (g.dr * g.rel_len) as usize, Elem::F32, 0.3),
    );
    let o = zeros(Elem::F32, (n * g.hq * g.hd) as usize);
    run(|b| {
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: None,
        };
        if prefill {
            attend::prefill(kit(), b, g, &src, &inp, p0, n, &o).unwrap();
        } else {
            attend::decode(kit(), b, g, &src, &inp, p0, n, &o).unwrap();
        }
    });
    read_bytes(&o)
}

/// The values the store's codes and scales stand for, rows `0..len`.
fn stored(s: &Store<B>, len: u32) -> (Vec<f32>, Vec<f32>) {
    let w = s.spec().kv_width;
    let per = (w / store8::group(w)) as usize;
    let (kc, vc) = s.kv(0);
    let (ks, vs) = s.scales(0).unwrap();
    let n = len as usize;
    let codes = |v: &V| read_bytes(v)[..n * w as usize].to_vec();
    let sc = |v: &V| read_f32(v)[..n * per].to_vec();
    (
        store8::dequant(&codes(kc), &sc(ks), w),
        store8::dequant(&codes(vc), &sc(vs), w),
    )
}

#[test]
fn rows_read_their_own_kv_in_the_8_bit_form() {
    // A row of one head-group (64 values, one scale) and of two 128-value groups (Inkling's layout).
    for (hkv, hd) in [(2u32, 32u32), (2, 128)] {
        let g = geo(hkv, hd);
        let cap = spec(hkv, hd).capacity;
        for (prefill, steps) in [
            (true, vec![5u32, 11, 1]),
            (false, vec![1, 2, 3, 4, 5, 6, 7, 8]),
        ] {
            let mut s = Store::new(&*backend(), spec(hkv, hd)).unwrap();
            let (mut raw_k, mut raw_v) = (Vec::new(), Vec::new());
            for n in steps {
                let p0 = s.len();
                let (got, k, v) = step(&mut s, &g, n, prefill);
                raw_k.extend(k);
                raw_v.extend(v);
                let (dk, dv) = stored(&s, s.len());
                let to_f32 = |b: &[u8]| -> Vec<f32> {
                    b.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c))
                        .collect()
                };
                // - NAX2 prefill (hd == 128) unpacks Q8 to 1 lossless half plane (SPLIT_KV = false),
                //   matching an F16 store holding the dequantized Q8 values bit-for-bit (`<= 2e-3` vs F32).
                // - NAX2 Q8 decode (hd == 128, QG == 128 on NAX hardware) runs cooperative native-int8
                //   MMA with factored FP32 scales, matching F32 dequant DecodeSimd to `rel_rms <= 1e-6`
                //   while clearly diverging from pre-quantization values (`rel_rms > 1e-3`).
                // - Decode on non-NAX hardware, hd != 128, and non-NAX prefill dequantize directly in
                //   FP32, matching an F32 store bit-for-bit.
                let ref_elem = if prefill && hd == 128 && kit().has_nax() {
                    Elem::F16
                } else {
                    Elem::F32
                };
                let want = attend_float(ref_elem, &g, &dk, &dv, cap, p0, n, prefill);
                let unq = attend_float(ref_elem, &g, &raw_k, &raw_v, cap, p0, n, prefill);
                if !prefill && hd == 128 && kit().has_nax() {
                    let got_f = to_f32(&got);
                    let diff_q = rel_rms(&got_f, &f64s(&to_f32(&want)));
                    assert!(
                        diff_q <= 1e-6,
                        "{hkv}×{hd}, decode {n} rows at {p0}: NAX2 Q8 vs F32 dequant rel_rms={diff_q:e}"
                    );
                    let diff_unq = rel_rms(&got_f, &f64s(&to_f32(&unq)));
                    assert!(
                        diff_unq > 1e-3,
                        "{hkv}×{hd}, decode {n} rows at {p0}: could not tell 8-bit from unquantized (rel_rms={diff_unq:e})"
                    );
                } else {
                    assert_eq!(
                        got, want,
                        "{hkv}×{hd}, prefill {prefill}, {n} rows at {p0}: the rows did not read the stored codes"
                    );
                    if prefill && hd == 128 && kit().has_nax() {
                        let want_f32 = attend_float(Elem::F32, &g, &dk, &dv, cap, p0, n, prefill);
                        let diff = rel_rms(&to_f32(&got), &f64s(&to_f32(&want_f32)));
                        assert!(
                            diff <= 2e-3,
                            "{hkv}×{hd} prefill vs F32 dequant ref rel_rms={diff:e}"
                        );
                    }
                    assert_ne!(
                        got, unq,
                        "the check could not tell 8-bit from the unquantized values"
                    );
                }
            }
        }
    }
}

#[test]
fn the_8_bit_codes_round_trip_within_half_a_step() {
    let (hkv, hd) = (2u32, 128u32);
    let g = geo(hkv, hd);
    let mut s = Store::new(&*backend(), spec(hkv, hd)).unwrap();
    let (_, k, v) = step(&mut s, &g, 7, true);
    let (dk, dv) = stored(&s, 7);
    for (raw, dq) in [(&k, &dk), (&v, &dv)] {
        for (grp, (a, b)) in raw.chunks(128).zip(dq.chunks(128)).enumerate() {
            let amax = a.iter().fold(0f32, |m, x| m.max(x.abs()));
            let step = amax / 127.0;
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= 0.5 * step * 1.0001,
                    "group {grp}: {x} → {y}, step {step}"
                );
            }
        }
    }
    // §6.1: 1,024 values per row in groups of 128 → 64 B of scales per visit per token.
    assert_eq!(store8::bytes_per_row(1024), 2 * 1024 + 64);
    let q8 = StoreSpec {
        elem: Elem::U8,
        ..StoreSpec::inkling2_mini(262_144)
    };
    let bf = StoreSpec::inkling2_mini(262_144);
    assert_eq!(
        bf.bytes() - q8.bytes(),
        8 * 262_144 * (4096 - 2112),
        "only the full visits shrink: 4,096 → 2,112 B per token each"
    );
}

fn upload_i32(v: &[i32]) -> V {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b = backend();
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, Elem::I32, v.len() as u64)
}

fn upload_u32(v: &[u32]) -> V {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let b = backend();
    let buf = b
        .alloc(bytes.len().max(4) as u64, BufKind::Scratch)
        .unwrap();
    b.write(&buf, 0, &bytes).unwrap();
    View::new(buf, Elem::U32, v.len() as u64)
}

fn build_conv_src(parents: &[u32]) -> Vec<i32> {
    let mut out = Vec::with_capacity(parents.len() * 3);
    for r in 0..parents.len() {
        let mut cur = r as i32;
        let mut past = 0i32;
        for _lag in 0..3 {
            if cur >= 0 {
                let p = parents[cur as usize];
                if p == u32::MAX {
                    cur = -1;
                    past = -1;
                } else {
                    cur = p as i32;
                }
            } else {
                past -= 1;
            }
            out.push(if cur >= 0 { cur } else { past });
        }
    }
    out
}

fn assert_q8_store_bytes_eq(fused: &Store<B>, unfused: &Store<B>, ctx: &str) {
    let (fk, fv) = fused.kv(0);
    let (uk, uv) = unfused.kv(0);
    assert_eq!(read_bytes(fk), read_bytes(uk), "{ctx}: ks mismatch");
    assert_eq!(read_bytes(fv), read_bytes(uv), "{ctx}: vs mismatch");
    let (fks, fvs) = fused.scales(0).unwrap();
    let (uks, uvs) = unfused.scales(0).unwrap();
    assert_eq!(read_bytes(fks), read_bytes(uks), "{ctx}: ksc mismatch");
    assert_eq!(read_bytes(fvs), read_bytes(uvs), "{ctx}: vsc mismatch");
    assert_eq!(
        read_bytes(fused.tail(0, Tail::KIn)),
        read_bytes(unfused.tail(0, Tail::KIn)),
        "{ctx}: KIn tail mismatch"
    );
    assert_eq!(
        read_bytes(fused.tail(0, Tail::VIn)),
        read_bytes(unfused.tail(0, Tail::VIn)),
        "{ctx}: VIn tail mismatch"
    );
}

#[allow(clippy::too_many_arguments)]
fn run_q8_step_compare(
    fused: &mut Store<B>,
    unfused: &mut Store<B>,
    hkv: u32,
    hd: u32,
    dynamic: bool,
    prefill: bool,
    rows: u32,
    conv_src: Option<&V>,
    seed: u64,
) {
    let w = hkv * hd;
    let k_len = fused.spec().conv_k;
    let qk_clip = 5.0f32;
    let eps = 1e-6f32;
    let pf = if prefill {
        fused.begin_prefill(rows).unwrap()
    } else {
        fused.begin_step(rows).unwrap()
    };
    let pu = if prefill {
        unfused.begin_prefill(rows).unwrap()
    } else {
        unfused.begin_step(rows).unwrap()
    };
    assert_eq!(pf, pu);

    let kp = upload(
        Elem::F32,
        &values(seed, (rows * w) as usize, Elem::F32, 1.5),
    );
    let vp = upload(
        Elem::F32,
        &values(seed + 1, (rows * w) as usize, Elem::F32, 1.2),
    );
    let kw = upload(
        Elem::BF16,
        &values(seed + 2, (w * k_len) as usize, Elem::BF16, 0.7),
    );
    let vw = upload(
        Elem::BF16,
        &values(seed + 3, (w * k_len) as usize, Elem::BF16, 0.7),
    );
    let k_proj = dynamic.then(|| {
        upload(
            Elem::F32,
            &values(seed + 4, (rows * hkv * k_len) as usize, Elem::F32, 0.5),
        )
    });
    let v_proj = dynamic.then(|| {
        upload(
            Elem::F32,
            &values(seed + 5, (rows * hkv * k_len) as usize, Elem::F32, 0.5),
        )
    });

    run(|b| {
        let dyn_pair = k_proj.as_ref().zip(v_proj.as_ref());
        let src = fused
            .conv_put_tree(
                kit(),
                b,
                0,
                &kp,
                &vp,
                &kw,
                &vw,
                dyn_pair,
                conv_src,
                hkv,
                hd,
                qk_clip,
                eps,
            )
            .unwrap();
        let sc = src.scales.as_ref().expect("Q8 scales");
        assert_eq!(sc.group, hd);

        let kc = zeros(Elem::F32, (rows * w) as usize);
        let vc = zeros(Elem::F32, (rows * w) as usize);
        let vn = zeros(Elem::F32, (rows * w) as usize);
        match dyn_pair {
            Some((kt, vt)) => {
                unfused
                    .conv_tree(
                        kit(),
                        b,
                        0,
                        Tail::KIn,
                        Conv::Dynamic {
                            w: &kw,
                            proj: kt,
                            heads: hkv,
                        },
                        &kp,
                        conv_src,
                        &kc,
                    )
                    .unwrap();
                unfused
                    .conv_tree(
                        kit(),
                        b,
                        0,
                        Tail::VIn,
                        Conv::Dynamic {
                            w: &vw,
                            proj: vt,
                            heads: hkv,
                        },
                        &vp,
                        conv_src,
                        &vc,
                    )
                    .unwrap();
            }
            None => {
                unfused
                    .conv_tree(
                        kit(),
                        b,
                        0,
                        Tail::KIn,
                        Conv::Static { w: &kw },
                        &kp,
                        conv_src,
                        &kc,
                    )
                    .unwrap();
                unfused
                    .conv_tree(
                        kit(),
                        b,
                        0,
                        Tail::VIn,
                        Conv::Static { w: &vw },
                        &vp,
                        conv_src,
                        &vc,
                    )
                    .unwrap();
            }
        }
        kit()
            .ops
            .l2_clip(b, &kc, rows, hkv, hd, None, qk_clip, None, &kc)
            .unwrap();
        small::rms_per_head(kit(), b, &vc, rows, hkv, hd, eps, &vn).unwrap();
        unfused.put(kit(), b, 0, &kc, &vn).unwrap();
    });

    assert_q8_store_bytes_eq(
        fused,
        unfused,
        &format!(
            "pre-commit {hkv}x{hd} dyn={dynamic} prefill={prefill} tree={} rows={rows}",
            conv_src.is_some()
        ),
    );
}

#[test]
fn q8_conv_put_tree_matches_unfused_zero_ulp() {
    for (hkv, hd) in [(2u32, 128u32), (1, 64)] {
        let sp = StoreSpec {
            capacity: 128,
            ..spec(hkv, hd)
        };
        for dynamic in [false, true] {
            let mut fused = Store::new(&*backend(), sp.clone()).unwrap();
            let mut unfused = Store::new(&*backend(), sp.clone()).unwrap();

            // 1. Prefill (rows = 64)
            run_q8_step_compare(
                &mut fused,
                &mut unfused,
                hkv,
                hd,
                dynamic,
                true,
                64,
                None,
                100,
            );
            run(|b| {
                fused.commit(kit(), b, 64).unwrap();
                unfused.commit(kit(), b, 64).unwrap();
            });
            assert_q8_store_bytes_eq(
                &fused,
                &unfused,
                &format!("post-prefill {hkv}x{hd} dyn={dynamic}"),
            );

            // 2. Step (rows = 1)
            run_q8_step_compare(
                &mut fused,
                &mut unfused,
                hkv,
                hd,
                dynamic,
                false,
                1,
                None,
                200,
            );
            run(|b| {
                fused.commit(kit(), b, 1).unwrap();
                unfused.commit(kit(), b, 1).unwrap();
            });
            assert_q8_store_bytes_eq(
                &fused,
                &unfused,
                &format!("post-step1 {hkv}x{hd} dyn={dynamic}"),
            );

            // 3. Step (rows = 8, partial commit a = 5)
            run_q8_step_compare(
                &mut fused,
                &mut unfused,
                hkv,
                hd,
                dynamic,
                false,
                8,
                None,
                300,
            );
            run(|b| {
                fused.commit(kit(), b, 5).unwrap();
                unfused.commit(kit(), b, 5).unwrap();
            });
            assert_q8_store_bytes_eq(
                &fused,
                &unfused,
                &format!("post-step8-commit5 {hkv}x{hd} dyn={dynamic}"),
            );

            // 4. Tree (rows = 8, conv_src + non-contiguous commit_path)
            let parents = [u32::MAX, 0, 0, 1, 1, 2, 3, 5];
            let cs = upload_i32(&build_conv_src(&parents));
            run_q8_step_compare(
                &mut fused,
                &mut unfused,
                hkv,
                hd,
                dynamic,
                false,
                8,
                Some(&cs),
                400,
            );
            let path = [0u32, 2, 5, 7];
            let pv = upload_u32(&path);
            run(|b| {
                fused.commit_path(kit(), b, &path, &pv).unwrap();
                unfused.commit_path(kit(), b, &path, &pv).unwrap();
            });
            assert_q8_store_bytes_eq(
                &fused,
                &unfused,
                &format!("post-tree-commit-path {hkv}x{hd} dyn={dynamic}"),
            );
        }
    }
}

#[test]
fn q8_conv_put_rejects_head_dim_not_equal_to_group() {
    // 2 heads of 32 → kv_width = 64 → store8::group(64) = 64 ≠ 32.
    let mut s = Store::new(&*backend(), spec(2, 32)).unwrap();
    s.begin_step(1).unwrap();
    let kp = upload(Elem::F32, &values(1, 64, Elem::F32, 1.0));
    let vp = upload(Elem::F32, &values(2, 64, Elem::F32, 1.0));
    let kw = upload(Elem::BF16, &values(3, 64 * 4, Elem::BF16, 0.5));
    let vw = upload(Elem::BF16, &values(4, 64 * 4, Elem::BF16, 0.5));
    run(|b| {
        let Err(err) = s.conv_put_tree(
            kit(),
            b,
            0,
            &kp,
            &vp,
            &kw,
            &vw,
            None,
            None,
            2,
            32,
            5.0,
            1e-6,
        ) else {
            panic!("expected store8 group mismatch error");
        };
        assert!(
            format!("{err}").contains("store8 group"),
            "unexpected error: {err}"
        );
    });
}
