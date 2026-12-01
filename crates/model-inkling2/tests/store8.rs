//! : the 8-bit store's write-before-read rule (EI-D9). Rows put into an 8-bit full visit and attended
//! there give the bytes of the same attention over an F32 store holding exactly the values the codes stand for: so
//! every row, itself included, read the stored 8-bit form of its own K and V, in decode steps of 1–8 rows and in
//! prefill; and not the values before quantization (the same attention on those differs).

#![cfg(target_os = "macos")]

mod gpu;

use gpu::*;
use gpu_rt::Elem;
use model_inkling2::attend::{self, AttnIn, Geometry, KvSrc};
use model_inkling2::small::Conv;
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
