//! Gate N0 correctness (Plan N): NVFP4 / MXFP8 expert kernels and dense BF16 kernels on Metal vs
//! the CPU `f64` oracle in `hrnax_ref::native`, bit-exact weight decode, and 0-ULP invariance
//! (M=1 gathered == M=8 bucketed, bucket CAP 8 == CAP 16). Synthetic weights only.

mod common;

use common::n0::{NativeHost, fast_tw_bytes, rand_bf16_bytes, rand_native};
use gpu_rt::{Backend, Elem, MetalBackend, View};
use hrnax_kernels::{HrnaxKernels, HwClass, N0PrefillCfg, NativeFmt, sort_slots};
use hrnax_ref::SplitMix64;
use hrnax_ref::native::{
    bf16_round_f64, bf16_to_f64, decode_bf16_le, e2m1_to_f64, e4m3_to_f64, e8m0_to_f64,
    matmul_dense_f64, mxfp8_half_fold_exact,
};

const H: u32 = 2304;
const I: u32 = 1152;

fn f16_bits(v: f64) -> u16 {
    half::f16::from_f64(v).to_bits()
}

fn read_u16(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u16> {
    gpu_rt::elem::host::bytes_u16(&common::read_raw(b, v))
}

fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    common::rel_rms(got, want)
}

fn run<F: FnOnce(&mut <MetalBackend as Backend>::Batch)>(b: &MetalBackend, f: F) {
    let mut batch = b.begin();
    f(&mut batch);
    b.wait(b.commit(batch)).expect("batch");
}

// ------------------------------------------------------------------ weight probes

#[test]
fn nvfp4_weight_decode_is_bit_exact_for_every_code_and_scale() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    // 16 rows x 256 k: every block holds codes 0..15 once; block scales walk all 254 finite E4M3
    // bytes (both signs, zero, subnormals, max).
    let (n, k) = (16u32, 256u32);
    let finite: Vec<u8> = (0u8..=0xFE).filter(|b| b & 0x7F != 0x7F).collect();
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    for blk in 0..(n * k / 16) as usize {
        let rot = blk % 16;
        codes.extend((0..16u8).map(|c| (c + rot as u8) % 16));
        scales.push(finite[blk % finite.len()]);
    }
    let packed = hrnax_ref::pack_fp4_e2m1_le(&codes);
    let w = common::upload_bytes(&b, Elem::U8, &packed);
    let sc = common::upload_bytes(&b, Elem::U8, &scales);
    let rexp = common::upload_bytes(&b, Elem::U8, &vec![0u8; n as usize]);
    let nk = (n * k) as usize;
    let dot = common::alloc_out(&b, Elem::F32, nk);
    let th = common::alloc_out(&b, Elem::F16, nk);
    let tb = common::alloc_out(&b, Elem::BF16, nk);
    run(&b, |batch| {
        kr.n0_probe(
            batch,
            NativeFmt::NvFp4,
            &w,
            &sc,
            &rexp,
            n,
            k,
            &dot,
            &th,
            &tb,
        )
        .unwrap();
    });
    let dot_v = common::read_f32(&b, &dot);
    let th_v = read_u16(&b, &th);
    let tb_v = read_u16(&b, &tb);
    for i in 0..nk {
        let want = e2m1_to_f64(codes[i]) * e4m3_to_f64(scales[i / 16]);
        assert_eq!(
            f64::from(dot_v[i]).to_bits(),
            want.to_bits(),
            "dot i={i} code={} scale={:#x}",
            codes[i],
            scales[i / 16]
        );
        assert_eq!(th_v[i], f16_bits(want), "half tile i={i}");
        assert_eq!(
            tb_v[i],
            hrnax_ref::native::f32_to_bf16_bits(want as f32),
            "bf16 tile i={i}"
        );
        assert_eq!(bf16_to_f64(tb_v[i]).to_bits(), want.to_bits());
    }
}

#[test]
fn mxfp8_weight_decode_is_bit_exact_for_every_code() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    // 12 rows x 256 k: each row holds all 254 finite E4M3 codes (+2 zeros); E8M0 block exponents
    // span [10, 246] across rows, each row within 15 of its max (half fold exact).
    let (n, k) = (12u32, 256u32);
    let row_codes: Vec<u8> = (0u8..=0xFF)
        .map(|c| if c & 0x7F == 0x7F { 0 } else { c })
        .collect();
    let bases = [10u8, 25, 60, 100, 119, 126, 127, 128, 150, 200, 231, 246];
    let mut codes = Vec::new();
    let mut scales = Vec::new();
    for (r, &base) in bases.iter().enumerate() {
        let rot = (r * 37) % 256;
        codes.extend((0..256).map(|i| row_codes[(i + rot) % 256]));
        for blk in 0..(k / 32) as u8 {
            scales.push(base - (blk * 2).min(base - 10).min(15));
        }
    }
    assert!(mxfp8_half_fold_exact(
        &codes, &scales, n as usize, k as usize
    ));
    let rexp_h = hrnax_ref::native::mxfp8_row_max_exp(&scales, n as usize, k as usize);
    let w = common::upload_bytes(&b, Elem::U8, &codes);
    let sc = common::upload_bytes(&b, Elem::U8, &scales);
    let rexp = common::upload_bytes(&b, Elem::U8, &rexp_h);
    let nk = (n * k) as usize;
    let dot = common::alloc_out(&b, Elem::F32, nk);
    let th = common::alloc_out(&b, Elem::F16, nk);
    let tb = common::alloc_out(&b, Elem::BF16, nk);
    run(&b, |batch| {
        kr.n0_probe(
            batch,
            NativeFmt::MxFp8,
            &w,
            &sc,
            &rexp,
            n,
            k,
            &dot,
            &th,
            &tb,
        )
        .unwrap();
    });
    let dot_v = common::read_f32(&b, &dot);
    let th_v = read_u16(&b, &th);
    let tb_v = read_u16(&b, &tb);
    for i in 0..nk {
        let r = i / k as usize;
        let e = scales[i / 32];
        let want = e4m3_to_f64(codes[i]) * e8m0_to_f64(e);
        assert_eq!(
            f64::from(dot_v[i]).to_bits(),
            want.to_bits(),
            "dot i={i} code={:#x} e={e}",
            codes[i]
        );
        let folded = e4m3_to_f64(codes[i]) * 2f64.powi(i32::from(e) - i32::from(rexp_h[r]));
        assert_eq!(th_v[i], f16_bits(folded), "half tile i={i}");
        assert_eq!(
            bf16_to_f64(tb_v[i]).to_bits(),
            folded.to_bits(),
            "bf16 tile i={i}"
        );
    }
}

// ------------------------------------------------------------------ expert decode / verify

struct Routing {
    rows: u32,
    topk: u32,
    ids: Vec<u32>,
}

fn routing(rng: &mut SplitMix64, rows: u32, topk: u32, experts: u32) -> Routing {
    let mut ids = Vec::new();
    for _ in 0..rows {
        let mut chosen: Vec<u32> = Vec::new();
        while chosen.len() < topk as usize {
            let e = (rng.next_u64() % u64::from(experts)) as u32;
            if !chosen.contains(&e) {
                chosen.push(e);
            }
        }
        ids.extend(chosen);
    }
    Routing { rows, topk, ids }
}

/// Oracle `out[slot] = W_{ids[slot]} · x[in(slot)]`.
fn oracle_slots(host: &NativeHost, x: &[f64], r: &Routing, in_is_slot: bool) -> Vec<f64> {
    let (n, k) = (host.n as usize, host.k as usize);
    let mut cache: Vec<Option<Vec<f64>>> = vec![None; host.experts as usize];
    let mut out = Vec::new();
    for slot in 0..(r.rows * r.topk) as usize {
        let e = r.ids[slot] as usize;
        if cache[e].is_none() {
            cache[e] = Some(host.decoded(e as u32));
        }
        let row = if in_is_slot {
            slot
        } else {
            slot / r.topk as usize
        };
        out.extend(matmul_dense_f64(
            &x[row * k..(row + 1) * k],
            cache[e].as_ref().unwrap(),
            1,
            n,
            k,
        ));
    }
    out
}

fn check_native_decode(fmt: NativeFmt, x_elem: Elem, seed: u64) {
    let b = common::backend();
    let kr: HrnaxKernels<MetalBackend> = common::kernels(&b, None);
    let mut rng = SplitMix64::new(seed);
    let (experts, rows, topk) = (8u32, 8u32, 4u32);
    let r = routing(&mut rng, rows, topk, experts);
    let nslots = rows * topk;
    let ids_all = common::upload_u32(&b, &r.ids);
    for (name, n, k, in_is_slot) in [("gate_up", 2 * I, H, false), ("down", H, I, true)] {
        let host = rand_native(&mut rng, fmt, experts, n, k);
        let mat = host.upload(&b);
        let in_rows = if in_is_slot { nslots } else { rows };
        let raw = common::rand_normal_f32(&mut rng, (in_rows * k) as usize, 0.8);
        let x_f64: Vec<f64> = if x_elem == Elem::F32 {
            raw.iter().map(|&v| f64::from(v)).collect()
        } else {
            common::round_elem_f64(x_elem, &raw)
        };
        let x = common::upload_f32(&b, x_elem, &raw);
        let want = oracle_slots(&host, &x_f64, &r, in_is_slot);

        // M=1 gathered, one row at a time.
        let per_slot = n as usize * 4;
        let mut m1_bytes = Vec::new();
        let out1 = common::alloc_out(&b, Elem::F32, (topk * n) as usize);
        for row in 0..rows {
            let ids = ids_all.slice(u64::from(row * topk), u64::from(topk));
            let xr = if in_is_slot {
                x.slice(u64::from(row * topk * k), u64::from(topk * k))
            } else {
                x.slice(u64::from(row * k), u64::from(k))
            };
            run(&b, |batch| {
                kr.n0_expert_m1(batch, &mat, &xr, &ids, topk, in_is_slot, false, &out1)
                    .unwrap();
            });
            m1_bytes.extend(common::read_raw(&b, &out1));
        }
        let m1: Vec<f32> = gpu_rt::elem::host::decode_f32(Elem::F32, &m1_bytes);
        let rel = rel_err(&m1, &want);
        println!(
            "{} {name} ({x_elem:?}) M=1 vs f64 oracle: rel_rms {rel:.3e}",
            fmt.name()
        );
        assert!(
            rel <= 1e-6,
            "{} {name} ({x_elem:?}) M=1 rel {rel:.3e}",
            fmt.name()
        );

        // M=8 bucketed with CAP 8 and CAP 16: byte-identical to M=1.
        for cap in [8u32, 16] {
            let out8 = common::alloc_out(&b, Elem::F32, (nslots * n) as usize);
            run(&b, |batch| {
                let bk = kr
                    .n0_bucket_plan(batch, &ids_all, rows, topk, experts, cap)
                    .unwrap();
                kr.n0_expert_bucket(batch, &mat, &x, &bk, in_is_slot, false, &out8)
                    .unwrap();
            });
            let got = common::read_raw(&b, &out8);
            for slot in 0..nslots as usize {
                assert_eq!(
                    &got[slot * per_slot..(slot + 1) * per_slot],
                    &m1_bytes[slot * per_slot..(slot + 1) * per_slot],
                    "{} {name} ({x_elem:?}): 0-ULP M=1 vs M=8 CAP={cap} slot {slot}",
                    fmt.name()
                );
            }
        }

        // Half inner sum variant (NVFP4 + F16): report its error, keep M=1 == M=8 for it too.
        if fmt == NativeFmt::NvFp4 && x_elem == Elem::F16 {
            let outh = common::alloc_out(&b, Elem::F32, (nslots * n) as usize);
            let outh1 = common::alloc_out(&b, Elem::F32, (topk * n) as usize);
            run(&b, |batch| {
                let bk = kr
                    .n0_bucket_plan(batch, &ids_all, rows, topk, experts, 8)
                    .unwrap();
                kr.n0_expert_bucket(batch, &mat, &x, &bk, in_is_slot, true, &outh)
                    .unwrap();
                let xr = if in_is_slot {
                    x.slice(0, u64::from(topk * k))
                } else {
                    x.slice(0, u64::from(k))
                };
                kr.n0_expert_m1(
                    batch,
                    &mat,
                    &xr,
                    &ids_all.slice(0, u64::from(topk)),
                    topk,
                    in_is_slot,
                    true,
                    &outh1,
                )
                .unwrap();
            });
            let got = common::read_f32(&b, &outh);
            let rel_h = rel_err(&got, &want);
            println!(
                "{} {name} half-inner-sum variant vs oracle: rel_rms {rel_h:.3e}",
                fmt.name()
            );
            assert!(rel_h < 1e-2, "half inner variant broken: {rel_h:.3e}");
            assert_eq!(
                common::read_raw(&b, &outh1),
                common::read_raw(&b, &outh)[..(topk * n) as usize * 4].to_vec(),
                "half-inner M=1 vs M=8 row 0"
            );
        }
    }
}

#[test]
fn nvfp4_expert_decode_matches_oracle_and_is_0ulp() {
    check_native_decode(NativeFmt::NvFp4, Elem::F16, 0x4E56_F401);
}

#[test]
fn mxfp8_expert_decode_matches_oracle_and_is_0ulp() {
    check_native_decode(NativeFmt::MxFp8, Elem::F16, 0x4D58_F801);
}

#[test]
fn nvfp4_expert_decode_f32_matches_oracle_and_is_0ulp() {
    check_native_decode(NativeFmt::NvFp4, Elem::F32, 0x4E56_F321);
}

#[test]
fn mxfp8_expert_decode_f32_matches_oracle_and_is_0ulp() {
    check_native_decode(NativeFmt::MxFp8, Elem::F32, 0x4D58_F321);
}

// ------------------------------------------------------------------ expert prefill

fn check_native_prefill(fmt: NativeFmt, seed: u64) {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        println!("skip: no NAX on this device");
        return;
    }
    let mut rng = SplitMix64::new(seed);
    // Light routing (~20 rows/expert: tail tiles) and heavy routing (96 rows/expert: TM=128 path).
    for (experts, rows, topk) in [(8u32, 40u32, 4u32), (4, 96, 4)] {
        check_native_prefill_routing(&b, &kr, &mut rng, fmt, experts, rows, topk);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_native_prefill_routing(
    b: &std::sync::Arc<MetalBackend>,
    kr: &HrnaxKernels<MetalBackend>,
    rng: &mut SplitMix64,
    fmt: NativeFmt,
    experts: u32,
    rows: u32,
    topk: u32,
) {
    let b = b.as_ref();
    let r = routing(rng, rows, topk, experts);
    let nslots = rows * topk;
    let (sids, ord) = sort_slots(&r.ids);
    let sids_v = common::upload_u32(b, &sids);
    let ord_v = common::upload_i32(b, &ord);
    for (n, k) in [(256u32, H), (192, I)] {
        let host = rand_native(rng, fmt, experts, n, k);
        let mat = host.upload(b);
        let decoded: Vec<Vec<f64>> = (0..experts).map(|e| host.decoded(e)).collect();
        for tw in [Elem::F16, Elem::BF16] {
            let raw = common::rand_normal_f32(rng, (nslots * k) as usize, 0.8);
            let x_f64 = common::round_elem_f64(tw, &raw);
            let x = common::upload_f32(b, tw, &raw);
            let mut want = Vec::new();
            for (i, &e) in sids.iter().enumerate() {
                let xr = &x_f64[i * k as usize..(i + 1) * k as usize];
                want.extend(matmul_dense_f64(
                    xr,
                    &decoded[e as usize],
                    1,
                    n as usize,
                    k as usize,
                ));
            }
            for cfg in [
                N0PrefillCfg {
                    tm: 32,
                    tn: 64,
                    tk: 64,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 64,
                    tk: 128,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 16,
                    tn: 32,
                    tk: 32,
                    nsg: 1,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 128,
                    tk: 64,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 128,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 256,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 128,
                    nsg: 2,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 16,
                    tk: 256,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 32,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 16,
                    tk: 64,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 16,
                    tk: 128,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 64,
                    nsg: 2,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 128,
                    tn: 32,
                    tk: 64,
                    nsg: 4,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 128,
                    tn: 64,
                    tk: 64,
                    nsg: 8,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 128,
                    tn: 32,
                    tk: 64,
                    nsg: 8,
                    db: true,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 64,
                    nsg: 4,
                    db: false,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 128,
                    tn: 32,
                    tk: 64,
                    nsg: 4,
                    db: false,
                    seg: 32,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 64,
                    nsg: 4,
                    db: true,
                    seg: 16,
                    tiny: false,
                },
                N0PrefillCfg {
                    tm: 64,
                    tn: 32,
                    tk: 64,
                    nsg: 4,
                    db: true,
                    seg: 16,
                    tiny: true,
                },
                N0PrefillCfg {
                    tm: 16,
                    tn: 32,
                    tk: 32,
                    nsg: 1,
                    db: false,
                    seg: 16,
                    tiny: false,
                },
            ] {
                if !k.is_multiple_of(cfg.tk) || (cfg.tiny && fmt != NativeFmt::NvFp4) {
                    continue;
                }
                let out = common::alloc_out(b, Elem::F32, (nslots * n) as usize);
                run(b, |batch| {
                    let tiles = kr
                        .n0_tile_plan(batch, &sids_v, &ord_v, nslots, experts, cfg.tm)
                        .unwrap();
                    kr.n0_expert_prefill(batch, &mat, &x, &tiles, nslots, cfg, &out)
                        .unwrap();
                });
                let got = common::read_f32(b, &out);
                let rel = rel_err(&got, &want);
                println!(
                    "{} prefill {n}x{k} TW={tw:?} {cfg:?}: rel_rms {rel:.3e}",
                    fmt.name()
                );
                assert!(rel <= 1e-6, "{} prefill rel {rel:.3e}", fmt.name());
            }
        }
    }
}

#[test]
fn nvfp4_expert_prefill_matches_oracle() {
    check_native_prefill(NativeFmt::NvFp4, 0x4E56_0002);
}

#[test]
fn mxfp8_expert_prefill_matches_oracle() {
    check_native_prefill(NativeFmt::MxFp8, 0x4D58_0002);
}

#[test]
fn copy_prefill_ceiling_matches_oracle() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }
    let mut rng = SplitMix64::new(0xC0B1);
    let (experts, rows, topk, n, k) = (4u32, 24u32, 2u32, 128u32, 256u32);
    let r = routing(&mut rng, rows, topk, experts);
    let nslots = rows * topk;
    let (sids, ord) = sort_slots(&r.ids);
    let sids_v = common::upload_u32(&b, &sids);
    let ord_v = common::upload_i32(&b, &ord);
    for tw in [Elem::F16, Elem::BF16] {
        let wb = fast_tw_bytes(&mut rng, tw, (experts * n * k) as usize);
        let w_f64: Vec<f64> = gpu_rt::elem::host::decode_f32(tw, &wb)
            .into_iter()
            .map(f64::from)
            .collect();
        let w = common::upload_bytes(&b, Elem::U8, &wb);
        let raw = common::rand_normal_f32(&mut rng, (nslots * k) as usize, 0.8);
        let x_f64 = common::round_elem_f64(tw, &raw);
        let x = common::upload_f32(&b, tw, &raw);
        let per = (n * k) as usize;
        let mut want = Vec::new();
        for (i, &e) in sids.iter().enumerate() {
            want.extend(matmul_dense_f64(
                &x_f64[i * k as usize..(i + 1) * k as usize],
                &w_f64[e as usize * per..(e as usize + 1) * per],
                1,
                n as usize,
                k as usize,
            ));
        }
        for direct in [false, true] {
            let cfg = N0PrefillCfg {
                tm: 16,
                tn: 64,
                tk: 64,
                nsg: 4,
                db: true,
                seg: 32,
                tiny: false,
            };
            let out = common::alloc_out(&b, Elem::F32, (nslots * n) as usize);
            run(&b, |batch| {
                let tiles = kr
                    .n0_tile_plan(batch, &sids_v, &ord_v, nslots, experts, cfg.tm)
                    .unwrap();
                kr.n0_copy_prefill(
                    batch, &w, experts, n, k, &x, &tiles, nslots, cfg, direct, &out,
                )
                .unwrap();
            });
            let rel = rel_err(&common::read_f32(&b, &out), &want);
            assert!(
                rel <= 1e-6,
                "copy prefill {tw:?} direct={direct}: {rel:.3e}"
            );
        }
    }
}

// ------------------------------------------------------------------ dense BF16

#[test]
fn bf16_dense_decode_matches_oracle_and_is_0ulp() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0xBF16_0001);
    for (n, k) in [(384u32, H), (2304, 3072), (1024, H)] {
        let wb = rand_bf16_bytes(&mut rng, n, k, 0.02);
        let w_f64 = decode_bf16_le(&wb);
        let w = common::upload_bytes(&b, Elem::U8, &wb);
        for xt in [Elem::F16, Elem::BF16] {
            let raw = common::rand_normal_f32(&mut rng, 16 * k as usize, 0.8);
            let x_f64 = common::round_elem_f64(xt, &raw);
            let x = common::upload_f32(&b, xt, &raw);
            let want = matmul_dense_f64(&x_f64, &w_f64, 16, n as usize, k as usize);
            let row_bytes = n as usize * 4;
            // M=1 per row.
            let out1 = common::alloc_out(&b, Elem::F32, n as usize);
            let mut m1 = Vec::new();
            for r in 0..16u32 {
                let xr = x.slice(u64::from(r * k), u64::from(k));
                run(&b, |batch| {
                    kr.n0_bf16_decode(batch, &w, n, k, &xr, 1, &out1).unwrap()
                });
                m1.extend(common::read_raw(&b, &out1));
            }
            let m1_f = gpu_rt::elem::host::decode_f32(Elem::F32, &m1);
            let rel = rel_err(&m1_f, &want);
            assert!(rel <= 1e-6, "bf16 decode {n}x{k} {xt:?} rel {rel:.3e}");
            for m in [2u32, 7, 8, 9, 12, 16] {
                let out = common::alloc_out(&b, Elem::F32, (m * n) as usize);
                let xm = x.slice(0, u64::from(m * k));
                run(&b, |batch| {
                    kr.n0_bf16_decode(batch, &w, n, k, &xm, m, &out).unwrap()
                });
                assert_eq!(
                    common::read_raw(&b, &out),
                    m1[..m as usize * row_bytes].to_vec(),
                    "bf16 decode {n}x{k} {xt:?}: 0-ULP M=1 vs M={m}"
                );
            }
        }
    }
}

#[test]
fn bf16_dense_prefill_matches_oracle() {
    let b = common::backend();
    let kr = common::kernels(&b, None);
    if kr.hw_class() != HwClass::Nax {
        return;
    }
    let mut rng = SplitMix64::new(0xBF16_0002);
    let (m, n, k) = (96u32, 384u32, H);
    let wb = rand_bf16_bytes(&mut rng, n, k, 0.02);
    let w_f64 = decode_bf16_le(&wb);
    let w = common::upload_bytes(&b, Elem::U8, &wb);
    let raw = common::rand_normal_f32(&mut rng, (m * k) as usize, 0.8);
    let x_f64: Vec<f64> = raw.iter().map(|&v| bf16_round_f64(f64::from(v))).collect();
    let x = common::upload_f32(&b, Elem::BF16, &raw);
    let want = matmul_dense_f64(&x_f64, &w_f64, m as usize, n as usize, k as usize);
    for tile in [(64u32, 64u32, 4u32), (32, 64, 2), (64, 128, 4)] {
        let out = common::alloc_out(&b, Elem::F32, (m * n) as usize);
        run(&b, |batch| {
            kr.n0_bf16_prefill(batch, &w, n, k, &x, m, tile, &out)
                .unwrap()
        });
        let rel = rel_err(&common::read_f32(&b, &out), &want);
        assert!(rel <= 1e-6, "bf16 prefill {tile:?} rel {rel:.3e}");
    }
}

#[test]
fn native_bucket_decode_cnt_9_to_16_match_oracle_and_are_0ulp() {
    let b = common::backend();
    let kr: HrnaxKernels<MetalBackend> = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x5616_C0DE);
    let (experts, topk) = (8u32, 4u32);
    let max_rows = 16u32;
    let max_slots = max_rows * topk;

    for (fmt, x_elem, half_inner) in [
        (NativeFmt::NvFp4, Elem::F16, false),
        (NativeFmt::NvFp4, Elem::F16, true),
        (NativeFmt::NvFp4, Elem::F32, false),
        (NativeFmt::MxFp8, Elem::F16, false),
        (NativeFmt::MxFp8, Elem::F32, false),
    ] {
        // Test both gate_up (K=2304, no tail) and down (K=1152, NVFP4 tail + in_is_slot=true).
        for (name, n, k, in_is_slot) in [("gate_up", 512u32, H, false), ("down", 512u32, I, true)] {
            let host = rand_native(&mut rng, fmt, experts, n, k);
            let mat = host.upload(&b);
            let in_rows = if in_is_slot { max_slots } else { max_rows };
            let raw = common::rand_normal_f32(&mut rng, (in_rows * k) as usize, 0.8);
            let x_f64: Vec<f64> = if x_elem == Elem::F32 {
                raw.iter().map(|&v| f64::from(v)).collect()
            } else {
                common::round_elem_f64(x_elem, &raw)
            };
            let x = common::upload_f32(&b, x_elem, &raw);
            let per_slot = n as usize * 4;

            for m in [8u32, 9, 10, 12, 16] {
                let nslots = m * topk;
                // Deterministic routing hitting bucket counts 1..=16 (including 9, 10, 11, 12, 13, 15, 16).
                let mut ids = Vec::with_capacity(nslots as usize);
                for row in 0..m {
                    let e0 = 0u32;
                    let e1 = (row % 2) + 1;
                    let e2 = if row < 3 { 3 } else { 4 };
                    let e3 = if row == 0 { 5 } else { 6 };
                    ids.extend_from_slice(&[e0, e1, e2, e3]);
                }
                let routing_m = Routing {
                    rows: m,
                    topk,
                    ids: ids.clone(),
                };
                let want = oracle_slots(&host, &x_f64, &routing_m, in_is_slot);
                let ids_dev = common::upload_u32(&b, &ids);

                let mut m1_bytes = Vec::new();
                let out1 = common::alloc_out(&b, Elem::F32, (topk * n) as usize);
                for row in 0..m {
                    let r_ids = ids_dev.slice(u64::from(row * topk), u64::from(topk));
                    let xr = if in_is_slot {
                        x.slice(u64::from(row * topk * k), u64::from(topk * k))
                    } else {
                        x.slice(u64::from(row * k), u64::from(k))
                    };
                    run(&b, |batch| {
                        kr.n0_expert_m1(
                            batch, &mat, &xr, &r_ids, topk, in_is_slot, half_inner, &out1,
                        )
                        .unwrap();
                    });
                    m1_bytes.extend(common::read_raw(&b, &out1));
                }

                let cap = m.next_power_of_two().clamp(2, 16);
                let out_bk = common::alloc_out(&b, Elem::F32, (nslots * n) as usize);
                let x_m = x.slice(0, u64::from(if in_is_slot { nslots } else { m } * k));
                run(&b, |batch| {
                    let bk = kr
                        .n0_bucket_plan(batch, &ids_dev, m, topk, experts, cap)
                        .unwrap();
                    kr.n0_expert_bucket(batch, &mat, &x_m, &bk, in_is_slot, half_inner, &out_bk)
                        .unwrap();
                });

                let got_raw = common::read_raw(&b, &out_bk);
                let got_f32: Vec<f32> = gpu_rt::elem::host::decode_f32(Elem::F32, &got_raw);
                let rel = rel_err(&got_f32, &want);
                let bar = if half_inner { 1e-2 } else { 1e-6 };
                assert!(
                    rel <= bar,
                    "{} {name} ({x_elem:?}, HI={half_inner}) M={m} vs f64 oracle: rel {rel:.3e} > {bar:.1e}",
                    fmt.name()
                );
                for slot in 0..nslots as usize {
                    assert_eq!(
                        &got_raw[slot * per_slot..(slot + 1) * per_slot],
                        &m1_bytes[slot * per_slot..(slot + 1) * per_slot],
                        "{} {name} ({x_elem:?}, HI={half_inner}) M={m} cap={cap}: 0-ULP vs M=1 at slot {slot}",
                        fmt.name()
                    );
                }
            }
        }
    }
}
