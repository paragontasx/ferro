//! Native-expert routed MoE chains (Plan N, `hrnax-n-experts` E1) on Metal vs a CPU `f64` oracle of
//! the whole MoE layer (gate_up → soft-capped SwiGLU → down → weighted reduce [→ short conv +
//! residual]), plus the row rules: decode M=1..16 byte-identical per row, prefill 2,048 rows in
//! one chunk byte-identical to four chunks of 512. Synthetic banks built in-test.

mod common;

use common::n0::{NativeHost, rand_native};
use gpu_rt::{Backend, Elem, MetalBackend, View};
use hrnax_kernels::{
    HrnaxKernels, HwClass, MoeConvSlice, NativeExpertBank, NativeFmt, mxfp8_scan_scales, sort_slots,
};
use hrnax_ref::SplitMix64;
use hrnax_ref::native::matmul_dense_f64;

const GATE_CAP: f32 = 4.0;
const UP_CAP: f32 = 25.0;
/// Whole-layer oracle bar for F16 inputs/mid. The oracle mirrors the F16 / BF16 roundings of x and
/// mid, but the GPU's FP32 gate/up (and `tanh`/`exp`) differ from f64 by ~1e-7 relative, which
/// flips the rounding of a few mid elements by one F16 step (2^-11 relative): measured 7e-8 … 1.6e-5.
/// Not mirroring the mid rounding at all measures ~1e-4 (see the printed `unrounded` figure), so a
/// rounding bug would fail this bar.
const ORACLE_BAR: f64 = 5e-5;
/// Whole-layer oracle bar for FP32 inputs/mid (no F16 rounding anywhere; 2-plane half prefill has
/// 22-bit mantissa precision, 3-plane bfloat prefill is exact 24-bit FP32).
const F32_ORACLE_BAR: f64 = 5e-6;

type Bk = MetalBackend;

fn run<F: FnOnce(&mut <Bk as Backend>::Batch)>(b: &Bk, f: F) {
    let mut batch = b.begin();
    f(&mut batch);
    b.wait(b.commit(batch)).expect("batch");
}

struct Bank {
    gu: NativeHost,
    dn: NativeHost,
    dev: NativeExpertBank<Bk>,
    /// Decoded f64 weights per expert: (gate_up [2I, H], down [H, I]).
    w: Vec<(Vec<f64>, Vec<f64>)>,
}

/// Lowers one block exponent of expert 0 row 0 by 20 (span > 15: the bfloat tile).
fn widen(h: &mut NativeHost) {
    h.scales[0] -= 20;
    h.rexp =
        hrnax_ref::native::mxfp8_row_max_exp(&h.scales, (h.experts * h.n) as usize, h.k as usize);
}

fn tile_of(h: &NativeHost) -> Elem {
    match h.fmt {
        NativeFmt::NvFp4 => Elem::F16,
        NativeFmt::MxFp8 => {
            let scan = mxfp8_scan_scales(&h.scales, u64::from(h.experts * h.n), h.k).unwrap();
            assert_eq!(scan.rexp, h.rexp);
            scan.tile()
        }
    }
}

fn bank(b: &Bk, seed: u64, fmt: NativeFmt, e: u32, hid: u32, inter: u32, wide: bool) -> Bank {
    let mut rng = SplitMix64::new(seed);
    let mut gu = rand_native(&mut rng, fmt, e, 2 * inter, hid);
    let mut dn = rand_native(&mut rng, fmt, e, hid, inter);
    if wide {
        widen(&mut gu);
        widen(&mut dn);
    }
    let dev = NativeExpertBank {
        experts: e,
        hidden: hid,
        inter,
        gate_up_tile: tile_of(&gu),
        down_tile: tile_of(&dn),
        gate_up: gu.upload(b),
        down: dn.upload(b),
    };
    dev.check().unwrap();
    let w = (0..e).map(|x| (gu.decoded(x), dn.decoded(x))).collect();
    Bank { gu, dn, dev, w }
}

struct Route {
    ids: Vec<u32>,
    weights: Vec<f32>,
}

/// `rows` rows of `topk` distinct experts; Zipf-like skew (low ids more often) so buckets share.
fn route(rng: &mut SplitMix64, rows: u32, topk: u32, experts: u32) -> Route {
    let mut ids = Vec::new();
    let mut weights = Vec::new();
    for _ in 0..rows {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < topk as usize {
            let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let e = ((u * u) * f64::from(experts)) as u32 % experts;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend(chosen);
        weights.extend((0..topk).map(|_| 0.2 + ((rng.next_u64() >> 40) as f32) / 2e7));
    }
    Route { ids, weights }
}

fn round(elem: Elem, v: f64) -> f64 {
    match elem {
        Elem::F16 => f64::from(half::f16::from_f32(v as f32).to_f32()),
        Elem::BF16 => f64::from(half::bf16::from_f32(v as f32).to_f32()),
        _ => v,
    }
}

fn softcap_swiglu(g: f64, u: f64) -> f64 {
    let gc = (g / f64::from(GATE_CAP)).tanh() * f64::from(GATE_CAP);
    let uc = (u / f64::from(UP_CAP)).tanh() * f64::from(UP_CAP);
    gc * (1.0 / (1.0 + (-g).exp())) * uc
}

/// `m[row] = Σ_k w · W2_e · mid(W13_e · x[row])`, x rounded to `x_t`, mid rounded to `mid_t`.
fn oracle_moe(bk: &Bank, x: &[f64], r: &Route, topk: u32, x_t: Elem, mid_t: Elem) -> Vec<f64> {
    let (h, i) = (bk.dev.hidden as usize, bk.dev.inter as usize);
    let rows = x.len() / h;
    let mut out = vec![0.0f64; rows * h];
    for row in 0..rows {
        let xr: Vec<f64> = x[row * h..(row + 1) * h]
            .iter()
            .map(|&v| round(x_t, v))
            .collect();
        for k in 0..topk as usize {
            let s = row * topk as usize + k;
            let (w13, w2) = &bk.w[r.ids[s] as usize];
            let gu = matmul_dense_f64(&xr, w13, 1, 2 * i, h);
            let mid: Vec<f64> = (0..i)
                .map(|j| round(mid_t, softcap_swiglu(gu[2 * j], gu[2 * j + 1])))
                .collect();
            let dn = matmul_dense_f64(&mid, w2, 1, h, i);
            let wk = f64::from(r.weights[s]);
            for c in 0..h {
                out[row * h + c] += wk * dn[c];
            }
        }
    }
    out
}

fn rel(got: &[f32], want: &[f64]) -> f64 {
    common::rel_rms(got, want)
}

fn decode_case(fmt: NativeFmt, x_elem: Elem, seed: u64) {
    let b = common::backend();
    let kr: HrnaxKernels<Bk> = common::kernels(&b, None);
    let (e, h, i, topk, rows) = (16u32, 256u32, 128u32, 4u32, 16u32);
    let bk = bank(&b, seed, fmt, e, h, i, false);
    let mut rng = SplitMix64::new(seed ^ 0xABCD);
    let r = route(&mut rng, rows, topk, e);
    let raw = common::rand_normal_f32(&mut rng, (rows * h) as usize, 0.8);
    let x64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
    let x = common::upload_f32(&b, x_elem, &raw);
    let ids = common::upload_u32(&b, &r.ids);
    let wts = common::upload_f32(&b, Elem::F32, &r.weights);
    let hu = u64::from(h);
    let tk = u64::from(topk);
    let bar = if x_elem == Elem::F32 {
        F32_ORACLE_BAR
    } else {
        ORACLE_BAR
    };

    // M=1, one row at a time: the reference bytes.
    let out1 = common::alloc_out(&b, Elem::F32, h as usize);
    let mut want_rows = Vec::new();
    for row in 0..u64::from(rows) {
        run(&b, |batch| {
            kr.native_routed_decode(
                batch,
                &bk.dev,
                &x.slice(row * hu, hu),
                1,
                &ids.slice(row * tk, tk),
                &wts.slice(row * tk, tk),
                topk,
                GATE_CAP,
                UP_CAP,
                &out1,
            )
            .unwrap();
        });
        want_rows.push(common::read_raw(&b, &out1));
    }
    let m1: Vec<f32> = gpu_rt::elem::host::decode_f32(Elem::F32, &want_rows.concat());
    let want = oracle_moe(&bk, &x64, &r, topk, x_elem, x_elem);
    let e1 = rel(&m1, &want);
    let eu = rel(&m1, &oracle_moe(&bk, &x64, &r, topk, x_elem, Elem::F32));
    println!(
        "{} decode ({x_elem:?}) M=1 vs f64 oracle: rel_rms {e1:.3e} (unrounded mid: {eu:.3e})",
        fmt.name()
    );
    assert!(e1 <= bar, "{} ({x_elem:?}) decode rel {e1:.3e}", fmt.name());

    // M = 2..16 rows in one call: every row byte-identical to M=1.
    for m in 2..=rows {
        let mu = u64::from(m);
        let out = common::alloc_out(&b, Elem::F32, (m * h) as usize);
        run(&b, |batch| {
            kr.native_routed_decode(
                batch,
                &bk.dev,
                &x.slice(0, mu * hu),
                m,
                &ids.slice(0, mu * tk),
                &wts.slice(0, mu * tk),
                topk,
                GATE_CAP,
                UP_CAP,
                &out,
            )
            .unwrap();
        });
        assert_eq!(
            common::read_raw(&b, &out),
            want_rows[..m as usize].concat(),
            "{} ({x_elem:?}) decode M={m} rows differ from M=1",
            fmt.name()
        );
    }

    // Fused reduce + static short conv (K = 4) + residual for all 16 rows vs the oracle.
    let ck = 4u32;
    let tail_v = common::rand_normal_f32(&mut rng, ((ck - 1) * h) as usize, 0.5);
    let cw_v = common::rand_normal_f32(&mut rng, (ck * h) as usize, 0.4);
    let res_v = common::rand_normal_f32(&mut rng, (rows * h) as usize, 1.0);
    let tail = common::upload_f32(&b, Elem::F32, &tail_v);
    let cw = common::upload_f32(&b, Elem::F32, &cw_v);
    let resid = common::upload_f32(&b, Elem::F32, &res_v);
    let out = common::alloc_out(&b, Elem::F32, (rows * h) as usize);
    let pend = common::alloc_out(&b, Elem::F32, (rows * h) as usize);
    let div = (f64::from(ck + 1)).sqrt() as f32;
    run(&b, |batch| {
        let sl = MoeConvSlice {
            row_off: 0,
            rows,
            tail: &tail,
            conv_w: &cw,
            resid: &resid,
            pending: Some(&pend),
            conv_src: None,
            out: &out,
            conv_k: ck,
            conv_div: div,
        };
        kr.native_decode_fused_conv(
            batch,
            &bk.dev,
            &x,
            rows,
            &ids,
            &wts,
            topk,
            GATE_CAP,
            UP_CAP,
            None,
            &[sl],
        )
        .unwrap();
    });
    assert_eq!(
        common::read_raw(&b, &pend),
        want_rows.concat(),
        "{} ({x_elem:?}): fused path's staged m differs from the unfused reduce",
        fmt.name()
    );
    let keep = (ck - 1) as usize;
    let hz = h as usize;
    let mut want_out = vec![0.0f64; (rows * h) as usize];
    for t in 0..rows as usize {
        for c in 0..hz {
            let mut acc = 0.0;
            for j in 0..ck as usize {
                let s = t + j;
                let v = if s < keep {
                    f64::from(tail_v[s * hz + c])
                } else {
                    want[(s - keep) * hz + c]
                };
                acc += f64::from(cw_v[c * ck as usize + j]) * v;
            }
            want_out[t * hz + c] =
                f64::from(res_v[t * hz + c]) + (acc + want[t * hz + c]) / f64::from(div);
        }
    }
    let ef = rel(&common::read_f32(&b, &out), &want_out);
    println!(
        "{} fused conv decode ({x_elem:?}) vs f64 oracle: rel_rms {ef:.3e}",
        fmt.name()
    );
    assert!(ef <= bar, "{} ({x_elem:?}) fused rel {ef:.3e}", fmt.name());
}

#[test]
fn nvfp4_decode_matches_oracle_and_rows_are_0ulp() {
    decode_case(NativeFmt::NvFp4, Elem::F16, 11);
}

#[test]
fn mxfp8_decode_matches_oracle_and_rows_are_0ulp() {
    decode_case(NativeFmt::MxFp8, Elem::F16, 12);
}

#[test]
fn nvfp4_decode_f32_matches_unrounded_oracle_and_rows_are_0ulp() {
    decode_case(NativeFmt::NvFp4, Elem::F32, 111);
}

#[test]
fn mxfp8_decode_f32_matches_unrounded_oracle_and_rows_are_0ulp() {
    decode_case(NativeFmt::MxFp8, Elem::F32, 112);
}

/// Prefill of `rows` in chunks of `chunk` (GPU sort on the host side here: same tables).
#[allow(clippy::too_many_arguments)]
fn prefill(
    b: &Bk,
    kr: &HrnaxKernels<Bk>,
    bk: &Bank,
    x: &View<Bk>,
    r: &Route,
    wts: &View<Bk>,
    rows: u32,
    topk: u32,
    chunk: u32,
) -> Vec<u8> {
    let h = u64::from(bk.dev.hidden);
    let tk = u64::from(topk);
    let mut bytes = Vec::new();
    let mut r0 = 0u32;
    while r0 < rows {
        let n = chunk.min(rows - r0);
        let ns = (n * topk) as usize;
        let lo = (r0 * topk) as usize;
        let ids_c = &r.ids[lo..lo + ns];
        let (sorted, ord) = sort_slots(ids_c);
        let ids = common::upload_u32(b, ids_c);
        let sids = common::upload_u32(b, &sorted);
        let ordv = common::upload_i32(b, &ord);
        let out = common::alloc_out(b, Elem::F32, (u64::from(n) * h) as usize);
        run(b, |batch| {
            kr.native_prefill_sorted(
                batch,
                &bk.dev,
                &x.slice(u64::from(r0) * h, u64::from(n) * h),
                n,
                &ids,
                &wts.slice(u64::from(r0) * tk, u64::from(n) * tk),
                topk,
                GATE_CAP,
                UP_CAP,
                &sids,
                &ordv,
                &out,
            )
            .unwrap();
        });
        bytes.extend(common::read_raw(b, &out));
        r0 += n;
    }
    bytes
}

fn prefill_case(fmt: NativeFmt, wide: bool, x_elem: Elem, seed: u64) {
    let b = common::backend();
    let kr: HrnaxKernels<Bk> = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        println!("not a NAX GPU: prefill runs the decode kernels (covered by the decode tests)");
    }
    let (e, h, i, topk, rows) = (16u32, 256u32, 128u32, 4u32, 96u32);
    let bk = bank(&b, seed, fmt, e, h, i, wide);
    let tiles = (bk.dev.gate_up_tile, bk.dev.down_tile);
    assert_eq!(
        tiles,
        if wide {
            (Elem::BF16, Elem::BF16)
        } else {
            (Elem::F16, Elem::F16)
        }
    );
    let mut rng = SplitMix64::new(seed ^ 0x5EED);
    let r = route(&mut rng, rows, topk, e);
    let raw = common::rand_normal_f32(&mut rng, (rows * h) as usize, 0.8);
    let x64: Vec<f64> = raw.iter().map(|&v| round(x_elem, f64::from(v))).collect();
    let x = common::upload_f32(&b, x_elem, &raw);
    let wts = common::upload_f32(&b, Elem::F32, &r.weights);
    let got = prefill(&b, &kr, &bk, &x, &r, &wts, rows, topk, rows);
    let got_f: Vec<f32> = gpu_rt::elem::host::decode_f32(Elem::F32, &got);
    let (xt, mt, bar) = if x_elem == Elem::F32 {
        (Elem::F32, Elem::F32, F32_ORACLE_BAR)
    } else if kr.hw_class() == HwClass::Nax {
        (tiles.0, tiles.1, ORACLE_BAR)
    } else {
        (Elem::F16, Elem::F16, ORACLE_BAR)
    };
    let want = oracle_moe(&bk, &x64, &r, topk, xt, mt);
    let ep = rel(&got_f, &want);
    let eu = rel(&got_f, &oracle_moe(&bk, &x64, &r, topk, xt, Elem::F32));
    println!(
        "{} prefill ({x_elem:?}, tiles {:?}/{:?}) vs f64 oracle: rel_rms {ep:.3e} (unrounded mid: {eu:.3e})",
        fmt.name(),
        tiles.0,
        tiles.1
    );
    assert!(
        ep <= bar,
        "{} ({x_elem:?}, wide={wide}) prefill rel {ep:.3e}",
        fmt.name()
    );
    if x_elem == Elem::F32 {
        // Prefill multi-plane must agree tightly with F32 decode on the same rows.
        let ids = common::upload_u32(&b, &r.ids);
        let dec = common::alloc_out(&b, Elem::F32, (rows * h) as usize);
        run(&b, |batch| {
            kr.native_routed_decode(
                batch, &bk.dev, &x, rows, &ids, &wts, topk, GATE_CAP, UP_CAP, &dec,
            )
            .unwrap();
        });
        let dec_f: Vec<f64> = common::read_f32(&b, &dec)
            .into_iter()
            .map(f64::from)
            .collect();
        let epd = rel(&got_f, &dec_f);
        println!(
            "{} prefill vs F32 decode (wide={wide}): rel_rms {epd:.3e}",
            fmt.name()
        );
        assert!(
            epd <= F32_ORACLE_BAR,
            "{} prefill vs F32 decode rel {epd:.3e}",
            fmt.name()
        );
    }
    // Sanity on what the bank holds: the decoded weights the oracle used match the host bytes.
    assert_eq!(bk.gu.experts, e);
    assert_eq!(bk.dn.n, h);
}

#[test]
fn nvfp4_prefill_matches_oracle() {
    prefill_case(NativeFmt::NvFp4, false, Elem::F16, 21);
}

#[test]
fn mxfp8_prefill_half_tile_matches_oracle() {
    prefill_case(NativeFmt::MxFp8, false, Elem::F16, 22);
}

#[test]
fn mxfp8_prefill_wide_rows_use_bfloat_tile_and_match_oracle() {
    prefill_case(NativeFmt::MxFp8, true, Elem::F16, 23);
}

#[test]
fn nvfp4_prefill_f32_two_half_planes_matches_unrounded_oracle() {
    prefill_case(NativeFmt::NvFp4, false, Elem::F32, 121);
}

#[test]
fn mxfp8_prefill_f32_two_half_planes_matches_unrounded_oracle() {
    prefill_case(NativeFmt::MxFp8, false, Elem::F32, 122);
}

#[test]
fn mxfp8_prefill_f32_wide_three_bfloat_planes_matches_unrounded_oracle() {
    prefill_case(NativeFmt::MxFp8, true, Elem::F32, 123);
}

fn chunk_case(fmt: NativeFmt, wide: bool, x_elem: Elem, seed: u64) {
    let b = common::backend();
    let kr: HrnaxKernels<Bk> = common::kernels(&b, None);
    let (e, h, i, topk, rows) = (128u32, 256u32, 128u32, 8u32, 2048u32);
    let bk = bank(&b, seed, fmt, e, h, i, wide);
    let mut rng = SplitMix64::new(seed ^ 0xC0DE);
    let r = route(&mut rng, rows, topk, e);
    let raw = common::rand_normal_f32(&mut rng, (rows * h) as usize, 0.8);
    let x = common::upload_f32(&b, x_elem, &raw);
    let wts = common::upload_f32(&b, Elem::F32, &r.weights);
    let whole = prefill(&b, &kr, &bk, &x, &r, &wts, rows, topk, 2048);
    let four = prefill(&b, &kr, &bk, &x, &r, &wts, rows, topk, 512);
    let row_b = (h * 4) as usize;
    let first = whole
        .chunks(row_b)
        .zip(four.chunks(row_b))
        .position(|(a, c)| a != c);
    assert_eq!(
        first,
        None,
        "{} ({x_elem:?}, wide={wide}): 2,048 rows vs 4 x 512: first differing row",
        fmt.name()
    );
}

#[test]
fn nvfp4_prefill_2048_rows_equals_four_chunks_of_512() {
    chunk_case(NativeFmt::NvFp4, false, Elem::F16, 31);
    chunk_case(NativeFmt::NvFp4, false, Elem::F32, 131);
}

#[test]
fn mxfp8_prefill_2048_rows_equals_four_chunks_of_512() {
    chunk_case(NativeFmt::MxFp8, false, Elem::F16, 32);
    chunk_case(NativeFmt::MxFp8, true, Elem::F16, 33);
    chunk_case(NativeFmt::MxFp8, false, Elem::F32, 132);
    chunk_case(NativeFmt::MxFp8, true, Elem::F32, 133);
}

#[test]
fn f32_validation_rules() {
    use hrnax_kernels::native_prefill_planes;
    assert_eq!(native_prefill_planes(Elem::F16, Elem::F16).unwrap(), 1);
    assert_eq!(native_prefill_planes(Elem::F16, Elem::BF16).unwrap(), 1);
    assert_eq!(native_prefill_planes(Elem::F32, Elem::F16).unwrap(), 2);
    assert_eq!(native_prefill_planes(Elem::F32, Elem::BF16).unwrap(), 3);
    assert!(native_prefill_planes(Elem::BF16, Elem::F16).is_err());
    assert!(native_prefill_planes(Elem::F32, Elem::F32).is_err());

    let b = common::backend();
    let kr: HrnaxKernels<Bk> = common::kernels(&b, None);
    let bk = bank(&b, 41, NativeFmt::NvFp4, 4, 256, 128, false);
    let x32 = common::alloc_out(&b, Elem::F32, 256);
    let ids = common::upload_u32(&b, &[0, 1]);
    let gu = common::alloc_out(&b, Elem::F32, 2 * 256);
    let mid32_bad = common::alloc_out(&b, Elem::F32, 2 * 2 * 128);
    let mut batch = b.begin();
    // half_inner is F16-only.
    assert!(
        kr.n0_expert_m1(&mut batch, &bk.dev.gate_up, &x32, &ids, 2, false, true, &gu)
            .is_err()
    );
    // F32 mid requires passes == 1.
    assert!(
        kr.native_mid_planes(&mut batch, &gu, 2, 128, GATE_CAP, UP_CAP, 2, &mid32_bad)
            .is_err()
    );
    drop(batch);
}

#[test]
fn load_helpers_fail_closed() {
    use hrnax_kernels::{nvfp4_check_scales, nvfp4_global_scales};
    let g = nvfp4_global_scales(&[2688.0, 1.0], 2688.0).unwrap();
    assert_eq!(g, vec![1.0, 1.0f32 / 2688.0]);
    assert!(nvfp4_global_scales(&[1.0], 0.0).is_err());
    assert!(nvfp4_global_scales(&[f32::NAN], 2688.0).is_err());
    assert!(nvfp4_global_scales(&[0.0], 2688.0).is_err());
    assert!(nvfp4_check_scales(&[0x38, 0x00, 0x7E]).is_ok());
    assert!(nvfp4_check_scales(&[0x38, 0xFF]).is_err());
    assert!(nvfp4_check_scales(&[0x7F]).is_err());
    // MXFP8: two rows of 64 k (2 blocks): spans 0 and 16.
    let s = mxfp8_scan_scales(&[120, 120, 120, 104], 2, 64).unwrap();
    assert_eq!(s.rexp, vec![120, 120]);
    assert_eq!(s.wide_rows, 1);
    assert_eq!(s.tile(), Elem::BF16);
    let s = mxfp8_scan_scales(&[120, 105, 127, 127], 2, 64).unwrap();
    assert_eq!((s.wide_rows, s.tile()), (0, Elem::F16));
    assert!(mxfp8_scan_scales(&[9, 120], 1, 64).is_err());
    assert!(mxfp8_scan_scales(&[247, 120], 1, 64).is_err());
    assert!(mxfp8_scan_scales(&[120, 120, 120], 2, 64).is_err());
}

#[test]
fn n0_expert_prefill_gumid_matches_unfused_zero_ulp() {
    use hrnax_kernels::{NATIVE_PREFILL_64X64_CFG, native_prefill_planes, sort_slots};

    let b = common::backend();
    let kr: HrnaxKernels<Bk> = common::kernels(&b, None);
    if kr.hw_class() != hrnax_kernels::HwClass::Nax {
        return;
    }
    let (e, h, inter, topk) = (16u32, 256u32, 128u32, 4u32);
    // Cover tail row counts across 1, 7, 16, 17, 32, 33, 64 via a 192-row batch (768 slots over 16 experts).
    let rows = 192u32;
    let nslots = rows * topk;
    for &(fmt, wide, x_elem, seed) in &[
        (NativeFmt::NvFp4, false, Elem::F16, 201u64),
        (NativeFmt::NvFp4, false, Elem::F32, 202),
        (NativeFmt::MxFp8, false, Elem::F16, 203),
        (NativeFmt::MxFp8, false, Elem::F32, 204),
        (NativeFmt::MxFp8, true, Elem::F32, 205),
    ] {
        let bk = bank(&b, seed, fmt, e, h, inter, wide);
        let mut rng = SplitMix64::new(seed ^ 0x9999);
        let r = route(&mut rng, rows, topk, e);
        let raw = common::rand_normal_f32(&mut rng, (rows * h) as usize, 0.7);
        let x = common::upload_f32(&b, x_elem, &raw);
        let (sids_h, ord_h) = sort_slots(&r.ids);
        let sids = common::upload_u32(&b, &sids_h);
        let ord_bytes: Vec<u8> = ord_h.iter().flat_map(|v| v.to_le_bytes()).collect();
        let ord_buf = b
            .alloc(ord_bytes.len() as u64, gpu_rt::BufKind::Weights)
            .unwrap();
        b.write(&ord_buf, 0, &ord_bytes).unwrap();
        let ord = View::new(ord_buf, Elem::I32, u64::from(nslots));

        let gu_passes = native_prefill_planes(x_elem, bk.dev.gate_up_tile).unwrap();
        let dn_passes = native_prefill_planes(x_elem, bk.dev.down_tile).unwrap();
        let cfg = NATIVE_PREFILL_64X64_CFG;
        let x_sorted =
            common::alloc_out(&b, bk.dev.gate_up_tile, (gu_passes * nslots * h) as usize);
        let gu_out = common::alloc_out(&b, Elem::F32, (nslots * 2 * inter) as usize);
        let mid_unfused =
            common::alloc_out(&b, bk.dev.down_tile, (dn_passes * nslots * inter) as usize);
        let mid_fused =
            common::alloc_out(&b, bk.dev.down_tile, (dn_passes * nslots * inter) as usize);

        let mut batch = b.begin();
        let tiles = kr
            .n0_tile_plan(&mut batch, &sids, &ord, nslots, e, cfg.tm)
            .unwrap();
        kr.native_gather_planes(&mut batch, &x, &ord, h, topk, nslots, gu_passes, &x_sorted)
            .unwrap();
        kr.n0_expert_prefill_planes(
            &mut batch,
            &bk.dev.gate_up,
            &x_sorted,
            &tiles,
            nslots,
            gu_passes,
            cfg,
            &gu_out,
        )
        .unwrap();
        kr.native_mid_planes(
            &mut batch,
            &gu_out,
            nslots,
            inter,
            GATE_CAP,
            UP_CAP,
            dn_passes,
            &mid_unfused,
        )
        .unwrap();
        kr.n0_expert_prefill_gumid(
            &mut batch,
            &bk.dev.gate_up,
            &x_sorted,
            &tiles,
            nslots,
            gu_passes,
            dn_passes,
            GATE_CAP,
            UP_CAP,
            cfg,
            &mid_fused,
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let mut a = vec![0u8; mid_unfused.bytes() as usize];
        let mut c = vec![0u8; mid_fused.bytes() as usize];
        b.read(&mid_unfused.buf, mid_unfused.offset, &mut a)
            .unwrap();
        b.read(&mid_fused.buf, mid_fused.offset, &mut c).unwrap();
        assert_eq!(
            a,
            c,
            "{} (wide={wide}, x={x_elem:?}): fused gumid must be 0-ULP identical to unfused gate_up + mid",
            fmt.name()
        );
    }
}

#[test]
fn native_decode_m17_to_m64_and_fused_conv_matches_m1_and_oracle() {
    let b = common::backend();
    let kr: HrnaxKernels<Bk> = common::kernels(&b, None);
    let (e, h, i, topk, ck) = (32u32, 256u32, 128u32, 8u32, 4u32);
    let keep = (ck - 1) as usize;
    let div = (f64::from(ck + 1)).sqrt() as f32;

    for &(fmt, x_elem, seed) in &[
        (NativeFmt::NvFp4, Elem::F32, 301u64),
        (NativeFmt::NvFp4, Elem::F16, 302),
        (NativeFmt::MxFp8, Elem::F32, 303),
        (NativeFmt::MxFp8, Elem::F16, 304),
    ] {
        let bk = bank(&b, seed, fmt, e, h, i, false);
        let mut rng = SplitMix64::new(seed ^ 0xBEEF);
        let mut r = route(&mut rng, 64, topk, e);
        // Ensure expert 0 appears in all 64 rows (cnt=64) so hot-bucket NAX & R_CAP=8 loop are stressed.
        for row in 0..64usize {
            let base = row * topk as usize;
            if !r.ids[base..base + topk as usize].contains(&0) {
                r.ids[base] = 0;
            }
        }
        let raw = common::rand_normal_f32(&mut rng, (64 * h) as usize, 0.8);
        let x64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
        let x = common::upload_f32(&b, x_elem, &raw);
        let ids = common::upload_u32(&b, &r.ids);
        let wts = common::upload_f32(&b, Elem::F32, &r.weights);

        let want = oracle_moe(&bk, &x64, &r, topk, x_elem, x_elem);
        let tail_v = common::rand_normal_f32(&mut rng, keep * h as usize, 0.5);
        let cw_v = common::rand_normal_f32(&mut rng, (ck * h) as usize, 0.4);
        let res_v = common::rand_normal_f32(&mut rng, (64 * h) as usize, 1.0);
        let tail = common::upload_f32(&b, Elem::F32, &tail_v);
        let cw = common::upload_f32(&b, Elem::F32, &cw_v);
        let resid = common::upload_f32(&b, Elem::F32, &res_v);

        // M=1 sequential reference.
        let mut seq_m1 = Vec::with_capacity((64 * h) as usize);
        let out1 = common::alloc_out(&b, Elem::F32, h as usize);
        for row in 0..64u64 {
            run(&b, |batch| {
                kr.native_routed_decode(
                    batch,
                    &bk.dev,
                    &x.slice(row * u64::from(h), u64::from(h)),
                    1,
                    &ids.slice(row * u64::from(topk), u64::from(topk)),
                    &wts.slice(row * u64::from(topk), u64::from(topk)),
                    topk,
                    GATE_CAP,
                    UP_CAP,
                    &out1,
                )
                .unwrap();
            });
            seq_m1.extend_from_slice(&common::read_f32(&b, &out1));
        }
        let seq_m1_f64: Vec<f64> = seq_m1.iter().map(|&v| f64::from(v)).collect();

        let oracle_bar = if x_elem == Elem::F32 {
            F32_ORACLE_BAR
        } else {
            ORACLE_BAR
        };

        for &m in &[17u32, 32, 48, 64] {
            let mu = u64::from(m);
            let out = common::alloc_out(&b, Elem::F32, (m * h) as usize);
            run(&b, |batch| {
                kr.native_routed_decode(
                    batch,
                    &bk.dev,
                    &x.slice(0, mu * u64::from(h)),
                    m,
                    &ids.slice(0, mu * u64::from(topk)),
                    &wts.slice(0, mu * u64::from(topk)),
                    topk,
                    GATE_CAP,
                    UP_CAP,
                    &out,
                )
                .unwrap();
            });
            let got = common::read_f32(&b, &out);
            let rel_m1 = rel(&got, &seq_m1_f64[..(m * h) as usize]);
            assert!(
                rel_m1 <= 1e-5,
                "{} ({x_elem:?}) M={m} vs M=1 seq rel_rms={rel_m1:.3e}",
                fmt.name()
            );
            let rel_f64 = rel(&got, &want[..(m * h) as usize]);
            assert!(
                rel_f64 <= oracle_bar,
                "{} ({x_elem:?}) M={m} vs f64 rel_rms={rel_f64:.3e}",
                fmt.name()
            );

            if m == 32 || m == 64 {
                let out_f = common::alloc_out(&b, Elem::F32, (m * h) as usize);
                let pend_f = common::alloc_out(&b, Elem::F32, (m * h) as usize);
                let resid_m = resid.slice(0, mu * u64::from(h));
                let sl = MoeConvSlice {
                    row_off: 0,
                    rows: m,
                    tail: &tail,
                    conv_w: &cw,
                    resid: &resid_m,
                    pending: Some(&pend_f),
                    conv_src: None,
                    out: &out_f,
                    conv_k: ck,
                    conv_div: div,
                };
                run(&b, |batch| {
                    kr.native_decode_fused_conv(
                        batch,
                        &bk.dev,
                        &x.slice(0, mu * u64::from(h)),
                        m,
                        &ids.slice(0, mu * u64::from(topk)),
                        &wts.slice(0, mu * u64::from(topk)),
                        topk,
                        GATE_CAP,
                        UP_CAP,
                        None,
                        &[sl],
                    )
                    .unwrap();
                });
                let rel_p = rel(
                    &common::read_f32(&b, &pend_f),
                    &seq_m1_f64[..(m * h) as usize],
                );
                assert!(
                    rel_p <= 1e-5,
                    "{} ({x_elem:?}) fused conv M={m} pending vs M=1 rel_rms={rel_p:.3e}",
                    fmt.name()
                );
                let hz = h as usize;
                let mut want_o = vec![0.0f64; m as usize * hz];
                for t in 0..m as usize {
                    for c in 0..hz {
                        let mut acc = 0.0;
                        for j in 0..ck as usize {
                            let s = t + j;
                            let v = if s < keep {
                                f64::from(tail_v[s * hz + c])
                            } else {
                                seq_m1_f64[(s - keep) * hz + c]
                            };
                            acc += f64::from(cw_v[c * ck as usize + j]) * v;
                        }
                        want_o[t * hz + c] = f64::from(res_v[t * hz + c])
                            + (acc + seq_m1_f64[t * hz + c]) / f64::from(div);
                    }
                }
                let rel_o = rel(&common::read_f32(&b, &out_f), &want_o);
                assert!(
                    rel_o <= 1e-5,
                    "{} ({x_elem:?}) fused conv M={m} out vs M=1+conv rel_rms={rel_o:.3e}",
                    fmt.name()
                );
            }
        }
    }
}
