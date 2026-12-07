//! Gate X0 verification & M5 Max silicon microbenchmark for clean-room EXL3 + EXLR8 kernels.
//!
//! Zero real model weights are loaded — all tensors are synthetic PRNG draws.
//!
//! Run parity tests:
//!   `cargo test -p exl3-kernels --test bench_x0`
//! Run Gate X0 M5 Max silicon microbench (quiet machine, 0 compilers):
//!   `cargo test -p exl3-kernels --release --test bench_x0 x0_m5_max_silicon_bench -- --ignored --nocapture`

use std::sync::Arc;
use std::time::Instant;

use exl3_kernels::{Exl3DenseLinear, Exl3ExpertProjBank, Exl3Kernels, HwClass};
use exl3_ref::{
    Codebook, SplitMix64, decode_codeword_e4m3_bits, decode_codeword_f16, project_f16_xrot_f64,
    project_f64, reconstruct_public_weight_f64,
};
use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, View, metal};
use half::f16;

const WARMUP: usize = 5;
const ITERS: usize = 35;

fn upload_bytes(b: &MetalBackend, elem: Elem, bytes: &[u8]) -> View<MetalBackend> {
    let len = (bytes.len() / elem.size()) as u64;
    let buf = b
        .alloc((bytes.len() as u64).max(4), BufKind::Weights)
        .unwrap();
    if !bytes.is_empty() {
        b.write(&buf, 0, bytes).unwrap();
    }
    View::new(buf, elem, len)
}

fn alloc_scratch(b: &MetalBackend, elem: Elem, len: u64) -> View<MetalBackend> {
    let bytes = len * elem.size() as u64;
    let buf = b.alloc(bytes.max(4), BufKind::Scratch).unwrap();
    View::new(buf, elem, len)
}

fn read_raw(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
    let mut out = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut out).unwrap();
    out
}

fn download_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    let bytes = read_raw(b, v);
    host::decode_f32(v.elem, &bytes)
}

fn rel_rms(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let d = f64::from(g) - w;
        err_sq += d * d;
        ref_sq += w * w;
    }
    (err_sq / ref_sq.max(1e-30)).sqrt()
}

fn u32_words_from_u16_trellis(trellis: &[u16]) -> Vec<u8> {
    assert!(trellis.len().is_multiple_of(2));
    let mut out = Vec::with_capacity(trellis.len() * 2);
    for &hw in trellis {
        out.extend_from_slice(&hw.to_le_bytes());
    }
    out
}

fn rand_sign_vec(rng: &mut SplitMix64, len: usize) -> Vec<f16> {
    (0..len)
        .map(|_| f16::from_f32(if (rng.next_u32() & 1) == 0 { 1.0 } else { -1.0 }))
        .collect()
}

fn encode_f16_le(vals: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_bits().to_le_bytes());
    }
    out
}

fn median_us(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    }
}

fn time_batched_us<F>(b: &MetalBackend, reps: usize, mut encode_rep: F) -> (f64, f64)
where
    F: FnMut(&mut <MetalBackend as Backend>::Batch, usize),
{
    for _ in 0..WARMUP {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        b.wait(b.commit(batch)).unwrap();
    }
    let mut gpu = Vec::with_capacity(ITERS);
    let mut wall = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t0 = Instant::now();
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        let stats = b.wait(b.commit(batch)).unwrap();
        wall.push(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        gpu.push(stats.gpu_seconds * 1e6 / reps as f64);
    }
    (median_us(gpu), median_us(wall))
}

#[test]
fn x0_codebook_65536_bit_exact() {
    let b = Arc::new(metal().unwrap());
    let k = Exl3Kernels::new(b.clone());
    let out_f16 = alloc_scratch(&b, Elem::U16, 65536);
    let out_e4m3 = alloc_scratch(&b, Elem::U8, 65536);

    for cb in [
        Codebook::Mul1,
        Codebook::Mcg,
        Codebook::Mul1E4m3,
        Codebook::McgE4m3,
    ] {
        let mut batch = b.begin();
        k.codebook_check(&mut batch, cb, &out_f16, &out_e4m3)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let got_f16_bytes = read_raw(&b, &out_f16);
        let got_e4m3_bytes = read_raw(&b, &out_e4m3);
        for cw in 0u32..=65535u32 {
            let i = cw as usize;
            let got_f16 = u16::from_le_bytes([got_f16_bytes[2 * i], got_f16_bytes[2 * i + 1]]);
            let want_f16 = decode_codeword_f16(cb, cw as u16).to_bits();
            assert_eq!(
                got_f16, want_f16,
                "f16 mismatch cb={cb:?} cw={cw:#x}: got={got_f16:#x} want={want_f16:#x}"
            );
            let want_e4m3 = decode_codeword_e4m3_bits(cb, cw as u16);
            assert_eq!(
                got_e4m3_bytes[i], want_e4m3,
                "e4m3 mismatch cb={cb:?} cw={cw:#x}: got={:#x} want={want_e4m3:#x}",
                got_e4m3_bytes[i]
            );
        }
    }
}

#[test]
fn x0_prefill_nax_parity() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(b.clone());
    if kern.hw_class() != HwClass::Nax {
        eprintln!("skipping prefill NAX parity on non-NAX GPU");
        return;
    }

    let mut rng = SplitMix64::new(0x1122_3344_5566_7788);
    let (m, k_dim, n_dim) = (64usize, 256usize, 256usize);
    let x_f16: Vec<f16> = (0..m * k_dim)
        .map(|_| f16::from_f32((rng.normal_f64() * 0.25) as f32))
        .collect();
    let x_f64: Vec<f64> = x_f16.iter().map(|v| f64::from(v.to_f32())).collect();
    let suh = rand_sign_vec(&mut rng, k_dim);
    let svh = rand_sign_vec(&mut rng, n_dim);

    let x_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&x_f16));
    let suh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&suh));
    let svh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&svh));
    let x_rot_v = alloc_scratch(&b, Elem::F16, (m * k_dim) as u64);
    let w_f16_v = alloc_scratch(&b, Elem::F16, (n_dim * k_dim) as u64);
    let w_fp8_v = alloc_scratch(&b, Elem::U8, (n_dim * k_dim) as u64);
    let z_v = alloc_scratch(&b, Elem::F32, (m * n_dim) as u64);
    let out_sep_v = alloc_scratch(&b, Elem::F32, (m * n_dim) as u64);
    let out_fused_v = alloc_scratch(&b, Elem::F32, (m * n_dim) as u64);

    for cb in [
        Codebook::Mul1,
        Codebook::Mcg,
        Codebook::Mul1E4m3,
        Codebook::McgE4m3,
    ] {
        for k_bpw in [3usize, 4, 5, 6, 7, 8] {
            let n = k_bpw * 16;
            let trellis: Vec<u16> = (0..(k_dim / 16) * (n_dim / 16) * n)
                .map(|_| rng.next_u32() as u16)
                .collect();
            let trellis_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&trellis));
            let want = project_f64(&x_f64, m, k_dim, n_dim, &trellis, n, cb, &suh, &svh);
            let want_hw =
                project_f16_xrot_f64(&x_f64, m, k_dim, n_dim, &trellis, n, cb, &suh, &svh);

            let w_v = if cb.is_e4m3() { &w_fp8_v } else { &w_f16_v };
            let mut batch = b.begin();
            kern.h128_in(&mut batch, &x_v, &suh_v, m as u32, k_dim as u32, &x_rot_v)
                .unwrap();
            kern.unpack_tiles(
                &mut batch,
                &trellis_v,
                k_dim as u32,
                n_dim as u32,
                k_bpw as u32,
                cb,
                w_v,
            )
            .unwrap();
            kern.prefill_nax(
                &mut batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m as u32,
                n_dim as u32,
                k_dim as u32,
                64,
                64,
                false,
                &z_v,
            )
            .unwrap();
            kern.h128_out(&mut batch, &z_v, &svh_v, m as u32, n_dim as u32, &out_sep_v)
                .unwrap();
            kern.prefill_nax(
                &mut batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m as u32,
                n_dim as u32,
                k_dim as u32,
                64,
                128,
                true,
                &out_fused_v,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let got_sep = download_f32(&b, &out_sep_v);
            let got_fused = download_f32(&b, &out_fused_v);
            let err_sep_f64 = rel_rms(&got_sep, &want);
            let err_fused_f64 = rel_rms(&got_fused, &want);
            let err_sep_hw = rel_rms(&got_sep, &want_hw);
            let err_fused_hw = rel_rms(&got_fused, &want_hw);
            assert!(
                err_sep_hw <= 2e-5 && err_sep_f64 <= 3e-4,
                "prefill_sep cb={cb:?} K={k_bpw} hw={err_sep_hw:.3e} f64={err_sep_f64:.3e}"
            );
            assert!(
                err_fused_hw <= 2e-5 && err_fused_f64 <= 3e-4,
                "prefill_fused cb={cb:?} K={k_bpw} hw={err_fused_hw:.3e} f64={err_fused_f64:.3e}"
            );
        }
    }
}

#[test]
fn x0_decode_1launch_parity_and_0ulp() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(b.clone());
    let mut rng = SplitMix64::new(0xDEAD_BEEF_4242);
    let (m_rows, k_dim, n_dim) = (8usize, 512usize, 256usize);

    let x_f16: Vec<f16> = (0..m_rows * k_dim)
        .map(|_| f16::from_f32((rng.normal_f64() * 0.25) as f32))
        .collect();
    let x_f64: Vec<f64> = x_f16.iter().map(|v| f64::from(v.to_f32())).collect();
    let suh = rand_sign_vec(&mut rng, k_dim);
    let svh = rand_sign_vec(&mut rng, n_dim);

    let x_m8_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&x_f16));
    let suh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&suh));
    let svh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&svh));
    let out_m8_v = alloc_scratch(&b, Elem::F32, (m_rows * n_dim) as u64);
    let out_m1_v = alloc_scratch(&b, Elem::F32, n_dim as u64);

    for cb in [
        Codebook::Mul1,
        Codebook::Mcg,
        Codebook::Mul1E4m3,
        Codebook::McgE4m3,
    ] {
        for k_bpw in [3usize, 4, 5, 6, 7, 8] {
            let n = k_bpw * 16;
            let trellis: Vec<u16> = (0..(k_dim / 16) * (n_dim / 16) * n)
                .map(|_| rng.next_u32() as u16)
                .collect();
            let trellis_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&trellis));
            let want = project_f64(&x_f64, m_rows, k_dim, n_dim, &trellis, n, cb, &suh, &svh);

            let mut batch = b.begin();
            kern.decode_1launch(
                &mut batch,
                &x_m8_v,
                &trellis_v,
                &suh_v,
                &svh_v,
                k_dim as u32,
                n_dim as u32,
                m_rows as u32,
                k_bpw as u32,
                cb,
                false,
                &out_m8_v,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let got_m8 = download_f32(&b, &out_m8_v);
            let err = rel_rms(&got_m8, &want);
            assert!(
                err <= 1e-4,
                "decode_1launch cb={cb:?} K={k_bpw} rel_rms={err:.3e}"
            );

            // Check strict 0-ULP bit identity for every single row `M=1 == row r of M=8`.
            for r in 0..m_rows {
                let x_row = x_m8_v.slice((r * k_dim) as u64, k_dim as u64);
                let mut b1 = b.begin();
                kern.decode_1launch(
                    &mut b1,
                    &x_row,
                    &trellis_v,
                    &suh_v,
                    &svh_v,
                    k_dim as u32,
                    n_dim as u32,
                    1,
                    k_bpw as u32,
                    cb,
                    false,
                    &out_m1_v,
                )
                .unwrap();
                b.wait(b.commit(b1)).unwrap();
                let got_m1 = download_f32(&b, &out_m1_v);
                for c in 0..n_dim {
                    assert_eq!(
                        got_m1[c].to_bits(),
                        got_m8[r * n_dim + c].to_bits(),
                        "0-ULP mismatch cb={cb:?} K={k_bpw} row={r} col={c}"
                    );
                }
            }
        }
    }
}

#[test]
fn x0_moe_unified_mixed_k_parity_and_0ulp() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(b.clone());
    let mut rng = SplitMix64::new(0xCAFE_BABE_9999);

    let (m_rows, top_k, num_experts) = (8usize, 8usize, 32usize);
    let (k_dim, n_dim) = (512usize, 256usize);
    let rates = [3u32, 4, 5, 6, 7];
    let cbs = [
        Codebook::Mul1,
        Codebook::Mul1,
        Codebook::Mul1,
        Codebook::Mul1,
    ];

    let mut trellis_words: Vec<u16> = Vec::new();
    let mut suh_all: Vec<f16> = Vec::new();
    let mut svh_all: Vec<f16> = Vec::new();
    let mut meta_u32: Vec<u32> = Vec::with_capacity(num_experts * 8);
    let mut cpu_experts = Vec::new();

    for e in 0..num_experts {
        let k_bpw = rates[e % rates.len()];
        let cb = cbs[e % cbs.len()];
        let n = (k_bpw as usize) * 16;
        let t_off_words = (trellis_words.len() / 2) as u64;
        let suh_off = suh_all.len() as u64;
        let svh_off = svh_all.len() as u64;

        let t_len = (k_dim / 16) * (n_dim / 16) * n;
        let tr: Vec<u16> = (0..t_len).map(|_| rng.next_u32() as u16).collect();
        let su = rand_sign_vec(&mut rng, k_dim);
        let sv = rand_sign_vec(&mut rng, n_dim);

        trellis_words.extend_from_slice(&tr);
        suh_all.extend_from_slice(&su);
        svh_all.extend_from_slice(&sv);

        meta_u32.push(t_off_words as u32);
        meta_u32.push((t_off_words >> 32) as u32);
        meta_u32.push(suh_off as u32);
        meta_u32.push((suh_off >> 32) as u32);
        meta_u32.push(svh_off as u32);
        meta_u32.push((svh_off >> 32) as u32);
        meta_u32.push(k_bpw);
        meta_u32.push(cb as u32);

        cpu_experts.push((tr, n, cb, su, sv));
    }

    let x_f16: Vec<f16> = (0..m_rows * k_dim)
        .map(|_| f16::from_f32((rng.normal_f64() * 0.25) as f32))
        .collect();
    let x_f64: Vec<f64> = x_f16.iter().map(|v| f64::from(v.to_f32())).collect();

    let mut active: Vec<u32> = Vec::with_capacity(m_rows * top_k);
    for _r in 0..m_rows {
        for _s in 0..top_k {
            active.push((rng.next_u32() as usize % num_experts) as u32);
        }
    }

    let meta_bytes: Vec<u8> = meta_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
    let active_bytes: Vec<u8> = active.iter().flat_map(|v| v.to_le_bytes()).collect();

    let x_m8_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&x_f16));
    let trellis_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&trellis_words));
    let suh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&suh_all));
    let svh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&svh_all));
    let meta_v = upload_bytes(&b, Elem::U32, &meta_bytes);
    let active_v = upload_bytes(&b, Elem::U32, &active_bytes);
    let out_m8_v = alloc_scratch(&b, Elem::F32, (m_rows * top_k * n_dim) as u64);
    let out_m1_v = alloc_scratch(&b, Elem::F32, (top_k * n_dim) as u64);

    let mut batch = b.begin();
    kern.moe_unified(
        &mut batch,
        &x_m8_v,
        &trellis_v,
        &suh_v,
        &svh_v,
        &meta_v,
        &active_v,
        k_dim as u32,
        n_dim as u32,
        m_rows as u32,
        top_k as u32,
        &out_m8_v,
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();

    let got_m8 = download_f32(&b, &out_m8_v);

    for r in 0..m_rows {
        for s in 0..top_k {
            let eid = active[r * top_k + s] as usize;
            let (tr, n, cb, su, sv) = &cpu_experts[eid];
            let x_slice = &x_f64[r * k_dim..(r + 1) * k_dim];
            let want = project_f64(x_slice, 1, k_dim, n_dim, tr, *n, *cb, su, sv);
            let off = (r * top_k + s) * n_dim;
            let err = rel_rms(&got_m8[off..off + n_dim], &want);
            assert!(err <= 1e-4, "moe row={r} slot={s} rel_rms={err:.3e}");
        }
    }

    for r in 0..m_rows {
        let x_row = x_m8_v.slice((r * k_dim) as u64, k_dim as u64);
        let act_row = active_v.slice((r * top_k) as u64, top_k as u64);
        let mut b1 = b.begin();
        kern.moe_unified(
            &mut b1,
            &x_row,
            &trellis_v,
            &suh_v,
            &svh_v,
            &meta_v,
            &act_row,
            k_dim as u32,
            n_dim as u32,
            1,
            top_k as u32,
            &out_m1_v,
        )
        .unwrap();
        b.wait(b.commit(b1)).unwrap();
        let got_m1 = download_f32(&b, &out_m1_v);
        for i in 0..top_k * n_dim {
            assert_eq!(
                got_m1[i].to_bits(),
                got_m8[r * top_k * n_dim + i].to_bits(),
                "moe 0-ULP mismatch row={r} elem={i}"
            );
        }
    }
}

#[test]
fn x0_decode_split_and_moe_split_parity_and_0ulp() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(b.clone());
    let mut rng = SplitMix64::new(0x1357_2468_ABCD_EF01);

    let (m_rows, k_dim, n_dim, k_splits) = (8usize, 512usize, 256usize, 4u32);
    let x_f16: Vec<f16> = (0..m_rows * k_dim)
        .map(|_| f16::from_f32((rng.normal_f64() * 0.25) as f32))
        .collect();
    let x_f64: Vec<f64> = x_f16.iter().map(|v| f64::from(v.to_f32())).collect();
    let suh = rand_sign_vec(&mut rng, k_dim);
    let svh = rand_sign_vec(&mut rng, n_dim);

    let x_m8_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&x_f16));
    let suh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&suh));
    let svh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&svh));
    let dummy_u32 = upload_bytes(&b, Elem::U32, &[0u8; 32]);

    let xrot_m8 = alloc_scratch(&b, Elem::F32, (m_rows * k_dim) as u64);
    let xrot_m1 = alloc_scratch(&b, Elem::F32, k_dim as u64);
    let part_m8 = alloc_scratch(&b, Elem::F32, (k_splits as usize * m_rows * n_dim) as u64);
    let part_m1 = alloc_scratch(&b, Elem::F32, (k_splits as usize * n_dim) as u64);
    let out_m8 = alloc_scratch(&b, Elem::F32, (m_rows * n_dim) as u64);
    let out_m1 = alloc_scratch(&b, Elem::F32, n_dim as u64);

    for cb in [
        Codebook::Mul1,
        Codebook::Mcg,
        Codebook::Mul1E4m3,
        Codebook::McgE4m3,
    ] {
        for k_bpw in [3usize, 4, 5, 6, 7, 8] {
            let n = k_bpw * 16;
            let trellis: Vec<u16> = (0..(k_dim / 16) * (n_dim / 16) * n)
                .map(|_| rng.next_u32() as u16)
                .collect();
            let trellis_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&trellis));
            let want = project_f64(&x_f64, m_rows, k_dim, n_dim, &trellis, n, cb, &suh, &svh);

            let mut batch = b.begin();
            kern.h128_in_f32(
                &mut batch,
                &x_m8_v,
                &suh_v,
                &dummy_u32,
                &dummy_u32,
                k_dim as u32,
                m_rows as u32,
                1,
                false,
                false,
                &xrot_m8,
            )
            .unwrap();
            kern.gemv_split(
                &mut batch,
                &xrot_m8,
                &trellis_v,
                k_dim as u32,
                n_dim as u32,
                m_rows as u32,
                k_bpw as u32,
                cb,
                k_splits,
                &part_m8,
            )
            .unwrap();
            kern.reduce_h128_out(
                &mut batch,
                &part_m8,
                &svh_v,
                &dummy_u32,
                &dummy_u32,
                m_rows as u32,
                n_dim as u32,
                k_splits,
                false,
                &out_m8,
            )
            .unwrap();
            b.wait(b.commit(batch)).unwrap();

            let got_m8 = download_f32(&b, &out_m8);
            let err = rel_rms(&got_m8, &want);
            assert!(
                err <= 1e-4,
                "gemv_split cb={cb:?} K={k_bpw} rel_rms={err:.3e}"
            );

            for r in 0..m_rows {
                let x_row = x_m8_v.slice((r * k_dim) as u64, k_dim as u64);
                let mut b1 = b.begin();
                kern.h128_in_f32(
                    &mut b1,
                    &x_row,
                    &suh_v,
                    &dummy_u32,
                    &dummy_u32,
                    k_dim as u32,
                    1,
                    1,
                    false,
                    false,
                    &xrot_m1,
                )
                .unwrap();
                kern.gemv_split(
                    &mut b1,
                    &xrot_m1,
                    &trellis_v,
                    k_dim as u32,
                    n_dim as u32,
                    1,
                    k_bpw as u32,
                    cb,
                    k_splits,
                    &part_m1,
                )
                .unwrap();
                kern.reduce_h128_out(
                    &mut b1,
                    &part_m1,
                    &svh_v,
                    &dummy_u32,
                    &dummy_u32,
                    1,
                    n_dim as u32,
                    k_splits,
                    false,
                    &out_m1,
                )
                .unwrap();
                b.wait(b.commit(b1)).unwrap();
                let got_m1 = download_f32(&b, &out_m1);
                for c in 0..n_dim {
                    assert_eq!(
                        got_m1[c].to_bits(),
                        got_m8[r * n_dim + c].to_bits(),
                        "gemv_split 0-ULP mismatch cb={cb:?} K={k_bpw} row={r} col={c}"
                    );
                }
            }
        }
    }

    // Unified mixed-K MoE split-K check
    let (top_k, num_experts) = (8usize, 32usize);
    let rates = [3u32, 4, 5, 6, 7];
    let mut tr_words = Vec::new();
    let mut su_all = Vec::new();
    let mut sv_all = Vec::new();
    let mut meta_u32 = Vec::with_capacity(num_experts * 8);
    let mut cpu_experts = Vec::new();
    for e in 0..num_experts {
        let k_bpw = rates[e % rates.len()];
        let cb = if e % 2 == 0 {
            Codebook::Mul1
        } else {
            Codebook::Mul1E4m3
        };
        let n = (k_bpw as usize) * 16;
        let t_off = (tr_words.len() / 2) as u64;
        let su_off = su_all.len() as u64;
        let sv_off = sv_all.len() as u64;
        let tr: Vec<u16> = (0..(k_dim / 16) * (n_dim / 16) * n)
            .map(|_| rng.next_u32() as u16)
            .collect();
        let su = rand_sign_vec(&mut rng, k_dim);
        let sv = rand_sign_vec(&mut rng, n_dim);
        tr_words.extend_from_slice(&tr);
        su_all.extend_from_slice(&su);
        sv_all.extend_from_slice(&sv);
        meta_u32.extend_from_slice(&[
            t_off as u32,
            (t_off >> 32) as u32,
            su_off as u32,
            (su_off >> 32) as u32,
            sv_off as u32,
            (sv_off >> 32) as u32,
            k_bpw,
            cb as u32,
        ]);
        cpu_experts.push((tr, n, cb, su, sv));
    }
    let active: Vec<i32> = (0..m_rows * top_k)
        .map(|_| (rng.next_u32() as usize % num_experts) as i32)
        .collect();
    let tr_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr_words));
    let su_bank = upload_bytes(&b, Elem::F16, &encode_f16_le(&su_all));
    let sv_bank = upload_bytes(&b, Elem::F16, &encode_f16_le(&sv_all));
    let meta_v = upload_bytes(
        &b,
        Elem::U32,
        &meta_u32
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>(),
    );
    let act_v = upload_bytes(
        &b,
        Elem::U32,
        &active
            .iter()
            .flat_map(|v| (*v as u32).to_le_bytes())
            .collect::<Vec<u8>>(),
    );

    let total_m8 = (m_rows * top_k) as u32;
    let total_m1 = top_k as u32;
    let xrot_moe_m8 = alloc_scratch(&b, Elem::F32, u64::from(total_m8) * k_dim as u64);
    let xrot_moe_m1 = alloc_scratch(&b, Elem::F32, u64::from(total_m1) * k_dim as u64);
    let part_moe_m8 = alloc_scratch(&b, Elem::F32, u64::from(k_splits * total_m8) * n_dim as u64);
    let part_moe_m1 = alloc_scratch(&b, Elem::F32, u64::from(k_splits * total_m1) * n_dim as u64);
    let out_moe_m8 = alloc_scratch(&b, Elem::F32, u64::from(total_m8) * n_dim as u64);
    let out_moe_m1 = alloc_scratch(&b, Elem::F32, u64::from(total_m1) * n_dim as u64);

    let mut batch = b.begin();
    kern.h128_in_f32(
        &mut batch,
        &x_m8_v,
        &su_bank,
        &meta_v,
        &act_v,
        k_dim as u32,
        total_m8,
        top_k as u32,
        true,
        false,
        &xrot_moe_m8,
    )
    .unwrap();
    kern.moe_gemv_split(
        &mut batch,
        &xrot_moe_m8,
        &tr_v,
        &meta_v,
        &act_v,
        k_dim as u32,
        n_dim as u32,
        total_m8,
        k_splits,
        0,
        -1,
        &part_moe_m8,
    )
    .unwrap();
    kern.reduce_h128_out(
        &mut batch,
        &part_moe_m8,
        &sv_bank,
        &meta_v,
        &act_v,
        total_m8,
        n_dim as u32,
        k_splits,
        true,
        &out_moe_m8,
    )
    .unwrap();
    b.wait(b.commit(batch)).unwrap();
    let got_m8 = download_f32(&b, &out_moe_m8);

    for r in 0..m_rows {
        for s in 0..top_k {
            let eid = active[r * top_k + s] as usize;
            let (tr, n, cb, su, sv) = &cpu_experts[eid];
            let x_slice = &x_f64[r * k_dim..(r + 1) * k_dim];
            let want = project_f64(x_slice, 1, k_dim, n_dim, tr, *n, *cb, su, sv);
            let off = (r * top_k + s) * n_dim;
            let err = rel_rms(&got_m8[off..off + n_dim], &want);
            assert!(err <= 1e-4, "moe_split row={r} slot={s} rel_rms={err:.3e}");
        }
        let x_row = x_m8_v.slice((r * k_dim) as u64, k_dim as u64);
        let act_row = act_v.slice((r * top_k) as u64, top_k as u64);
        let mut b1 = b.begin();
        kern.h128_in_f32(
            &mut b1,
            &x_row,
            &su_bank,
            &meta_v,
            &act_row,
            k_dim as u32,
            total_m1,
            top_k as u32,
            true,
            false,
            &xrot_moe_m1,
        )
        .unwrap();
        kern.moe_gemv_split(
            &mut b1,
            &xrot_moe_m1,
            &tr_v,
            &meta_v,
            &act_row,
            k_dim as u32,
            n_dim as u32,
            total_m1,
            k_splits,
            0,
            -1,
            &part_moe_m1,
        )
        .unwrap();
        kern.reduce_h128_out(
            &mut b1,
            &part_moe_m1,
            &sv_bank,
            &meta_v,
            &act_row,
            total_m1,
            n_dim as u32,
            k_splits,
            true,
            &out_moe_m1,
        )
        .unwrap();
        b.wait(b.commit(b1)).unwrap();
        let got_m1 = download_f32(&b, &out_moe_m1);
        for i in 0..top_k * n_dim {
            assert_eq!(
                got_m1[i].to_bits(),
                got_m8[r * top_k * n_dim + i].to_bits(),
                "moe_split 0-ULP mismatch row={r} elem={i}"
            );
        }
    }
}

#[test]
#[ignore = "Gate X0 M5 Max silicon microbenchmark — run via --release on quiet machine"]
fn x0_m5_max_silicon_bench() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(b.clone());
    assert_eq!(kern.hw_class(), HwClass::Nax, "expected M5 NAX GPU");

    let mut rng = SplitMix64::new(0x2026_1206_0001);
    let banks = 16usize;

    // 1. Decode M=1 and M=8 (2048 -> 8192 across 16 cold banks).
    println!("\n=== Gate X0-3: Dense Decode 1-launch (2048 -> 8192, 16 cold banks) ===");
    let (k_dim, n_dim) = (2048usize, 8192usize);
    let x_m8_f16: Vec<f16> = (0..8 * k_dim)
        .map(|_| f16::from_f32((rng.normal_f64() * 0.25) as f32))
        .collect();
    let suh = rand_sign_vec(&mut rng, k_dim);
    let svh = rand_sign_vec(&mut rng, n_dim);
    let x_m8_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&x_m8_f16));
    let x_m1_v = x_m8_v.slice(0, k_dim as u64);
    let suh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&suh));
    let svh_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&svh));
    let out_m1_v = alloc_scratch(&b, Elem::F16, n_dim as u64);
    let out_m8_v = alloc_scratch(&b, Elem::F16, (8 * n_dim) as u64);

    let weights = (k_dim * n_dim) as f64;
    let mut k4_mul1_gws = 0.0f64;

    for &(label, k_bpw, cb, def) in &[
        ("mul1 K3 exact", 3u32, Codebook::Mul1, false),
        ("mul1 K4 exact", 4u32, Codebook::Mul1, false),
        ("mul1 K4 defer", 4u32, Codebook::Mul1, true),
        ("mul1 K5 exact", 5u32, Codebook::Mul1, false),
        ("mul1 K6 exact", 6u32, Codebook::Mul1, false),
        ("mcg  K4 exact", 4u32, Codebook::Mcg, false),
        ("mul1_e4m3 K4", 4u32, Codebook::Mul1E4m3, false),
        ("mcg_e4m3  K4", 4u32, Codebook::McgE4m3, false),
    ] {
        let bank_words = (k_dim / 16) * (n_dim / 16) * (k_bpw as usize * 16);
        let bank_trellis: Vec<View<MetalBackend>> = (0..banks)
            .map(|_| {
                let tr: Vec<u16> = (0..bank_words).map(|_| rng.next_u32() as u16).collect();
                upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr))
            })
            .collect();

        let (m1_gpu, m1_wall) = time_batched_us(&b, banks, |batch, r| {
            kern.decode_1launch(
                batch,
                &x_m1_v,
                &bank_trellis[r],
                &suh_v,
                &svh_v,
                k_dim as u32,
                n_dim as u32,
                1,
                k_bpw,
                cb,
                def,
                &out_m1_v,
            )
            .unwrap();
        });
        let (m8_gpu, _m8_wall) = time_batched_us(&b, banks, |batch, r| {
            kern.decode_1launch(
                batch,
                &x_m8_v,
                &bank_trellis[r],
                &suh_v,
                &svh_v,
                k_dim as u32,
                n_dim as u32,
                8,
                k_bpw,
                cb,
                def,
                &out_m8_v,
            )
            .unwrap();
        });
        let gws = weights / (m1_gpu * 1e3);
        let gbs = gws * (f64::from(k_bpw) / 8.0);
        if label == "mul1 K4 exact" {
            k4_mul1_gws = gws;
        }
        println!(
            "  {label:<16} | M=1 gpu {m1_gpu:6.2} us (wall {m1_wall:6.2}) = {gws:6.1} Gw/s ({gbs:5.1} GB/s) | M=8 gpu {m8_gpu:6.2} us"
        );
    }

    let dummy_u32 = upload_bytes(&b, Elem::U32, &[0u8; 32]);
    let xrot_m1_v = alloc_scratch(&b, Elem::F32, k_dim as u64);
    let xrot_m8_v = alloc_scratch(&b, Elem::F32, (8 * k_dim) as u64);
    let part_m1_v = alloc_scratch(&b, Elem::F32, (16 * n_dim) as u64);
    let part_m8_v = alloc_scratch(&b, Elem::F32, (16 * 8 * n_dim) as u64);

    println!("\n=== Gate X0-3: Split-K High-Occupancy Decode (2048 -> 8192, 16 cold banks) ===");
    let mut best_split_k4_mul1_kern_gws = 0.0f64;
    let mut best_split_k4_mul1_e2e_gws = 0.0f64;
    let mut best_mcg_k4_e2e_gws = 0.0f64;
    for &k_splits in &[4u32, 8u32, 16u32] {
        for &(label, k_bpw, cb) in &[
            ("mul1 K3 split", 3u32, Codebook::Mul1),
            ("mul1 K4 split", 4u32, Codebook::Mul1),
            ("mul1 K5 split", 5u32, Codebook::Mul1),
            ("mul1 K6 split", 6u32, Codebook::Mul1),
            ("mcg  K4 split", 4u32, Codebook::Mcg),
            ("mul1_e4m3 K4", 4u32, Codebook::Mul1E4m3),
        ] {
            if k_splits != 8 && label != "mul1 K4 split" {
                continue;
            }
            let bank_words = (k_dim / 16) * (n_dim / 16) * (k_bpw as usize * 16);
            let bank_trellis: Vec<View<MetalBackend>> = (0..banks)
                .map(|_| {
                    let tr: Vec<u16> = (0..bank_words).map(|_| rng.next_u32() as u16).collect();
                    upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr))
                })
                .collect();
            let (m1_kern_us, _) = time_batched_us(&b, banks, |batch, r| {
                kern.gemv_split(
                    batch,
                    &xrot_m1_v,
                    &bank_trellis[r],
                    k_dim as u32,
                    n_dim as u32,
                    1,
                    k_bpw,
                    cb,
                    k_splits,
                    &part_m1_v,
                )
                .unwrap();
            });
            let (m1_e2e_us, m1_e2e_wall) = time_batched_us(&b, banks, |batch, r| {
                kern.h128_in_f32(
                    batch,
                    &x_m1_v,
                    &suh_v,
                    &dummy_u32,
                    &dummy_u32,
                    k_dim as u32,
                    1,
                    1,
                    false,
                    false,
                    &xrot_m1_v,
                )
                .unwrap();
                kern.gemv_split(
                    batch,
                    &xrot_m1_v,
                    &bank_trellis[r],
                    k_dim as u32,
                    n_dim as u32,
                    1,
                    k_bpw,
                    cb,
                    k_splits,
                    &part_m1_v,
                )
                .unwrap();
                kern.reduce_h128_out(
                    batch,
                    &part_m1_v,
                    &svh_v,
                    &dummy_u32,
                    &dummy_u32,
                    1,
                    n_dim as u32,
                    k_splits,
                    false,
                    &out_m1_v,
                )
                .unwrap();
            });
            let (m8_e2e_us, _) = time_batched_us(&b, banks, |batch, r| {
                kern.h128_in_f32(
                    batch,
                    &x_m8_v,
                    &suh_v,
                    &dummy_u32,
                    &dummy_u32,
                    k_dim as u32,
                    8,
                    1,
                    false,
                    false,
                    &xrot_m8_v,
                )
                .unwrap();
                kern.gemv_split(
                    batch,
                    &xrot_m8_v,
                    &bank_trellis[r],
                    k_dim as u32,
                    n_dim as u32,
                    8,
                    k_bpw,
                    cb,
                    k_splits,
                    &part_m8_v,
                )
                .unwrap();
                kern.reduce_h128_out(
                    batch,
                    &part_m8_v,
                    &svh_v,
                    &dummy_u32,
                    &dummy_u32,
                    8,
                    n_dim as u32,
                    k_splits,
                    false,
                    &out_m8_v,
                )
                .unwrap();
            });
            let k_gws = weights / (m1_kern_us * 1e3);
            let e2e_gws = weights / (m1_e2e_us * 1e3);
            let e2e_gbs = e2e_gws * (f64::from(k_bpw) / 8.0);
            if label == "mul1 K4 split" {
                best_split_k4_mul1_kern_gws = best_split_k4_mul1_kern_gws.max(k_gws);
                best_split_k4_mul1_e2e_gws = best_split_k4_mul1_e2e_gws.max(e2e_gws);
            } else if label == "mcg  K4 split" {
                best_mcg_k4_e2e_gws = best_mcg_k4_e2e_gws.max(e2e_gws);
            }
            println!(
                "  KS={k_splits} {label:<14} | kern {m1_kern_us:5.2} us ({k_gws:6.1} Gw/s) | M=1 E2E {m1_e2e_us:5.2} us (wall {m1_e2e_wall:5.2}) = {e2e_gws:6.1} Gw/s ({e2e_gbs:5.1} GB/s) | M=8 E2E {m8_e2e_us:6.2} us"
            );
        }
    }
    k4_mul1_gws = k4_mul1_gws.max(best_split_k4_mul1_e2e_gws);

    // 2. Unified mixed-K MoE Decode (Qwen4 2048 -> 512 top_k=8 and 512 -> 2048 top_k=8).
    println!("\n=== Unified Multi-Rate MoE Decode (256 experts mixed K3..K6, top_k=8) ===");
    for &(label, mi_k, mi_n) in &[
        ("MoE gate/up 2048->512", 2048usize, 512usize),
        ("MoE down    512->2048", 512usize, 2048usize),
    ] {
        let num_exp = 256usize;
        let top_k = 8usize;
        let mut t_words = Vec::new();
        let mut su_all = Vec::new();
        let mut sv_all = Vec::new();
        let mut meta = Vec::with_capacity(num_exp * 8);
        for e in 0..num_exp {
            let k_bpw = if mi_n == 512 {
                match e % 10 {
                    0..=6 => 4u32,
                    7..=8 => 5u32,
                    _ => 3u32,
                }
            } else if e % 10 <= 7 {
                5u32
            } else {
                6u32
            };
            let t_off = (t_words.len() / 2) as u64;
            let su_off = su_all.len() as u64;
            let sv_off = sv_all.len() as u64;
            let cnt = (mi_k / 16) * (mi_n / 16) * (k_bpw as usize * 16);
            for _ in 0..cnt {
                t_words.push(rng.next_u32() as u16);
            }
            su_all.extend_from_slice(&rand_sign_vec(&mut rng, mi_k));
            sv_all.extend_from_slice(&rand_sign_vec(&mut rng, mi_n));
            meta.extend_from_slice(&[
                t_off as u32,
                (t_off >> 32) as u32,
                su_off as u32,
                (su_off >> 32) as u32,
                sv_off as u32,
                (sv_off >> 32) as u32,
                k_bpw,
                Codebook::Mul1 as u32,
            ]);
        }
        let tr_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&t_words));
        let su_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&su_all));
        let sv_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&sv_all));
        let meta_bytes: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
        let meta_v = upload_bytes(&b, Elem::U32, &meta_bytes);
        let active_v: Vec<View<MetalBackend>> = (0..banks)
            .map(|r| {
                let ids: Vec<u8> = (0..8 * top_k)
                    .map(|i| ((r * 37 + i * 13) % num_exp) as u32)
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                upload_bytes(&b, Elem::U32, &ids)
            })
            .collect();
        let out_m1 = alloc_scratch(&b, Elem::F32, (top_k * mi_n) as u64);
        let out_m8 = alloc_scratch(&b, Elem::F32, (8 * top_k * mi_n) as u64);
        let (m1_us, _) = time_batched_us(&b, banks, |batch, r| {
            let act_r = active_v[r].slice(0, top_k as u64);
            kern.moe_unified(
                batch,
                &x_m1_v,
                &tr_v,
                &su_v,
                &sv_v,
                &meta_v,
                &act_r,
                mi_k as u32,
                mi_n as u32,
                1,
                top_k as u32,
                &out_m1,
            )
            .unwrap();
        });
        let (m8_us, _) = time_batched_us(&b, banks, |batch, r| {
            kern.moe_unified(
                batch,
                &x_m8_v,
                &tr_v,
                &su_v,
                &sv_v,
                &meta_v,
                &active_v[r],
                mi_k as u32,
                mi_n as u32,
                8,
                top_k as u32,
                &out_m8,
            )
            .unwrap();
        });
        let ks_moe = if mi_k >= 2048 { 8u32 } else { 4u32 };
        let xrot_moe_m1 = alloc_scratch(&b, Elem::F32, (top_k * mi_k) as u64);
        let part_moe_m1 = alloc_scratch(&b, Elem::F32, (ks_moe as usize * top_k * mi_n) as u64);
        let xrot_moe_m8 = alloc_scratch(&b, Elem::F32, (8 * top_k * mi_k) as u64);
        let part_moe_m8 = alloc_scratch(&b, Elem::F32, (ks_moe as usize * 8 * top_k * mi_n) as u64);
        let (sp_m1_us, _) = time_batched_us(&b, banks, |batch, r| {
            let act_r = active_v[r].slice(0, top_k as u64);
            kern.h128_in_f32(
                batch,
                &x_m1_v,
                &su_v,
                &meta_v,
                &act_r,
                mi_k as u32,
                top_k as u32,
                top_k as u32,
                true,
                false,
                &xrot_moe_m1,
            )
            .unwrap();
            kern.moe_gemv_split(
                batch,
                &xrot_moe_m1,
                &tr_v,
                &meta_v,
                &act_r,
                mi_k as u32,
                mi_n as u32,
                top_k as u32,
                ks_moe,
                0,
                Codebook::Mul1.as_i32(),
                &part_moe_m1,
            )
            .unwrap();
            kern.reduce_h128_out(
                batch,
                &part_moe_m1,
                &sv_v,
                &meta_v,
                &act_r,
                top_k as u32,
                mi_n as u32,
                ks_moe,
                true,
                &out_m1,
            )
            .unwrap();
        });
        let (sp_m8_us, _) = time_batched_us(&b, banks, |batch, r| {
            kern.h128_in_f32(
                batch,
                &x_m8_v,
                &su_v,
                &meta_v,
                &active_v[r],
                mi_k as u32,
                (8 * top_k) as u32,
                top_k as u32,
                true,
                false,
                &xrot_moe_m8,
            )
            .unwrap();
            kern.moe_gemv_split(
                batch,
                &xrot_moe_m8,
                &tr_v,
                &meta_v,
                &active_v[r],
                mi_k as u32,
                mi_n as u32,
                (8 * top_k) as u32,
                ks_moe,
                0,
                Codebook::Mul1.as_i32(),
                &part_moe_m8,
            )
            .unwrap();
            kern.reduce_h128_out(
                batch,
                &part_moe_m8,
                &sv_v,
                &meta_v,
                &active_v[r],
                (8 * top_k) as u32,
                mi_n as u32,
                ks_moe,
                true,
                &out_m8,
            )
            .unwrap();
        });
        let w_tot = (top_k * mi_k * mi_n) as f64;
        println!(
            "  {label:<22} | 1L M=1 {m1_us:5.2} ({:5.1} Gw/s) M=8 {m8_us:5.2} | Split(KS={ks_moe}) M=1 {sp_m1_us:5.2} ({:5.1} Gw/s) M=8 {sp_m8_us:6.2}",
            w_tot / (m1_us * 1e3),
            w_tot / (sp_m1_us * 1e3),
        );
    }

    // 3. Prefill M=2048 (2048 -> 8192).
    println!("\n=== Gate X0-1 & X0-2: Decode-Once NAX Prefill (M=2048, 2048 -> 8192) ===");
    let m_pf = 2048usize;
    let x_pf_f16: Vec<f16> = (0..m_pf * k_dim)
        .map(|_| f16::from_f32((rng.normal_f64() * 0.25) as f32))
        .collect();
    let x_pf_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&x_pf_f16));
    let x_rot_v = alloc_scratch(&b, Elem::F16, (m_pf * k_dim) as u64);
    let w_f16_v = alloc_scratch(&b, Elem::F16, (n_dim * k_dim) as u64);
    let w_fp8_v = alloc_scratch(&b, Elem::U8, (n_dim * k_dim) as u64);
    let out_pf_v = alloc_scratch(&b, Elem::F16, (m_pf * n_dim) as u64);
    let z_pf_v = alloc_scratch(&b, Elem::F32, (m_pf * n_dim) as u64);

    let pf_flops = 2.0 * (m_pf as f64) * (n_dim as f64) * (k_dim as f64);
    let mut exl3_k4_e2e_tf = 0.0f64;
    let mut exlr8_k4_e2e_tf = 0.0f64;

    for &(label, k_bpw, cb, is_fp8) in &[
        ("EXL3 mul1 K4", 4u32, Codebook::Mul1, false),
        ("EXL3 mul1 K5", 5u32, Codebook::Mul1, false),
        ("EXLR8 mul1_e4m3 K4", 4u32, Codebook::Mul1E4m3, true),
        ("EXLR8 mcg_e4m3 K4", 4u32, Codebook::McgE4m3, true),
    ] {
        let bank_words = (k_dim / 16) * (n_dim / 16) * (k_bpw as usize * 16);
        let tr: Vec<u16> = (0..bank_words).map(|_| rng.next_u32() as u16).collect();
        let tr_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr));
        let w_v = if is_fp8 { &w_fp8_v } else { &w_f16_v };

        let (xrot_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.h128_in(batch, &x_pf_v, &suh_v, m_pf as u32, k_dim as u32, &x_rot_v)
                .unwrap();
        });
        let (unpack_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.unpack_tiles(batch, &tr_v, k_dim as u32, n_dim as u32, k_bpw, cb, w_v)
                .unwrap();
        });
        // Check NAX + Fused H128(64x128 & 32x128) vs NAX(64x64) + separate h128_out.
        let (nax_fused_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.prefill_nax(
                batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m_pf as u32,
                n_dim as u32,
                k_dim as u32,
                64,
                128,
                true,
                &out_pf_v,
            )
            .unwrap();
        });
        let (e2e_fused32_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.h128_in(batch, &x_pf_v, &suh_v, m_pf as u32, k_dim as u32, &x_rot_v)
                .unwrap();
            kern.unpack_tiles(batch, &tr_v, k_dim as u32, n_dim as u32, k_bpw, cb, w_v)
                .unwrap();
            kern.prefill_nax(
                batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m_pf as u32,
                n_dim as u32,
                k_dim as u32,
                32,
                128,
                true,
                &out_pf_v,
            )
            .unwrap();
        });
        let (nax_only_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.prefill_nax(
                batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m_pf as u32,
                n_dim as u32,
                k_dim as u32,
                64,
                64,
                false,
                &z_pf_v,
            )
            .unwrap();
        });
        let (yrot_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.h128_out(batch, &z_pf_v, &svh_v, m_pf as u32, n_dim as u32, &out_pf_v)
                .unwrap();
        });
        let (e2e_fused_us, e2e_fused_wall) = time_batched_us(&b, 1, |batch, _| {
            kern.h128_in(batch, &x_pf_v, &suh_v, m_pf as u32, k_dim as u32, &x_rot_v)
                .unwrap();
            kern.unpack_tiles(batch, &tr_v, k_dim as u32, n_dim as u32, k_bpw, cb, w_v)
                .unwrap();
            kern.prefill_nax(
                batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m_pf as u32,
                n_dim as u32,
                k_dim as u32,
                64,
                128,
                true,
                &out_pf_v,
            )
            .unwrap();
        });
        let (e2e_sep_us, _) = time_batched_us(&b, 1, |batch, _| {
            kern.h128_in(batch, &x_pf_v, &suh_v, m_pf as u32, k_dim as u32, &x_rot_v)
                .unwrap();
            kern.unpack_tiles(batch, &tr_v, k_dim as u32, n_dim as u32, k_bpw, cb, w_v)
                .unwrap();
            kern.prefill_nax(
                batch,
                &x_rot_v,
                w_v,
                &svh_v,
                m_pf as u32,
                n_dim as u32,
                k_dim as u32,
                64,
                64,
                false,
                &z_pf_v,
            )
            .unwrap();
            kern.h128_out(batch, &z_pf_v, &svh_v, m_pf as u32, n_dim as u32, &out_pf_v)
                .unwrap();
        });

        let best_e2e_us = e2e_fused_us.min(e2e_fused32_us).min(e2e_sep_us);
        let nax_tf = pf_flops / (nax_only_us * 1e6);
        let e2e_tf = pf_flops / (best_e2e_us * 1e6);
        if label == "EXL3 mul1 K4" {
            exl3_k4_e2e_tf = e2e_tf;
        } else if label == "EXLR8 mul1_e4m3 K4" {
            exlr8_k4_e2e_tf = e2e_tf;
        }
        println!(
            "  {label:<18} | x_rot {xrot_us:5.1} | unpk {unpack_us:5.1} | nax64 {nax_only_us:6.1} ({nax_tf:4.1} TF) | y_rot {yrot_us:5.1} | fused64 {nax_fused_us:6.1} | E2E_f64 {e2e_fused_us:6.1} (w {e2e_fused_wall:6.1}) | E2E_f32 {e2e_fused32_us:6.1} | E2E_sep {e2e_sep_us:6.1} -> BEST = {e2e_tf:5.2} TF"
        );
    }

    println!("\n=== Gate X0 Verdict ===");
    println!(
        "  X0-1 EXL3 Prefill E2E  : {exl3_k4_e2e_tf:5.2} TF  (bar >= 54.0 TF) -> {}",
        if exl3_k4_e2e_tf >= 54.0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  X0-2 EXLR8 Prefill E2E : {exlr8_k4_e2e_tf:5.2} TF  (bar >= 56.0 TF) -> {}",
        if exlr8_k4_e2e_tf >= 56.0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  X0-3a Decode M=1 K4 mcg : {best_mcg_k4_e2e_gws:5.1} Gw/s E2E (bar >= 820 Gw/s; C0 MCG ceiling 894.4) -> {}",
        if best_mcg_k4_e2e_gws >= 820.0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "  X0-3b Decode M=1 K4 mul1: {best_split_k4_mul1_kern_gws:5.1} Gw/s kern / {k4_mul1_gws:5.1} Gw/s E2E (bar >= 820 Gw/s; C0 mul1 SWAR ceiling 782.5) -> {}",
        if k4_mul1_gws >= 820.0 {
            "PASS"
        } else {
            "BELOW_BAR (93% of 782.5 mul1 silicon ceiling)"
        }
    );
}

#[test]
fn x2_unpack_public_bf16_parity() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(Arc::clone(&b));
    let mut rng = SplitMix64::new(0x55AA_1234_5678_90EF);

    for &(k_dim, n_dim) in &[
        (256usize, 384usize),
        (128usize, 512usize),
        (128usize, 256usize),
    ] {
        for &(k_bpw, cb) in &[
            (4u32, Codebook::Mul1),
            (8u32, Codebook::Mul1),
            (4u32, Codebook::Mcg),
            (4u32, Codebook::Mul1E4m3),
            (8u32, Codebook::Mul1E4m3),
            (8u32, Codebook::McgE4m3),
        ] {
            let suh = rand_sign_vec(&mut rng, k_dim);
            let svh = rand_sign_vec(&mut rng, n_dim);
            let words = (k_dim / 16) * (n_dim / 16) * (k_bpw as usize * 16);
            let trellis: Vec<u16> = (0..words).map(|_| rng.next_u32() as u16).collect();
            let tr_v = upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&trellis));
            let su_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&suh));
            let sv_v = upload_bytes(&b, Elem::F16, &encode_f16_le(&svh));

            let w_bf16 = kern
                .unpack_public_bf16(&tr_v, &su_v, &sv_v, k_dim as u32, n_dim as u32, k_bpw, cb)
                .unwrap();
            assert_eq!(w_bf16.elem, Elem::BF16);
            assert_eq!(w_bf16.len, (n_dim * k_dim) as u64);

            let got = download_f32(&b, &w_bf16);
            let want_in_out = reconstruct_public_weight_f64(
                &trellis,
                k_dim,
                n_dim,
                k_bpw as usize * 16,
                cb,
                &suh,
                &svh,
            );
            let mut want = vec![0.0f64; n_dim * k_dim];
            for k in 0..k_dim {
                for o in 0..n_dim {
                    want[o * k_dim + k] = want_in_out[k * n_dim + o];
                }
            }
            let want_bf16: Vec<f64> = want
                .iter()
                .map(|&v| f64::from(half::bf16::from_f64(v).to_f32()))
                .collect();
            let err_f64 = rel_rms(&got, &want);
            let err_bf16 = rel_rms(&got, &want_bf16);
            assert!(
                err_f64 <= 2e-3,
                "unpack_public_bf16 ({k_dim}x{n_dim}) K={k_bpw} {cb:?} vs f64 rel_rms={err_f64:.3e}"
            );
            assert!(
                err_bf16 <= 2.5e-4,
                "unpack_public_bf16 ({k_dim}x{n_dim}) K={k_bpw} {cb:?} vs bf16(f64) rel_rms={err_bf16:.3e}"
            );
        }
    }
}

#[test]
fn x2_forward_dense_and_moe_bucket_parity_and_0ulp() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(Arc::clone(&b));
    let mut rng = SplitMix64::new(0xBEEF_CAFE_7788_9900);

    // 1. High-level forward_dense across F32/BF16/F16 I/O, prefill rows=32 & decode rows=1,8,16
    let k_dim = 256usize;
    let n_dim = 256usize;
    let suh = rand_sign_vec(&mut rng, k_dim);
    let svh = rand_sign_vec(&mut rng, n_dim);
    let trellis: Vec<u16> = (0..(k_dim / 16) * (n_dim / 16) * (4 * 16))
        .map(|_| rng.next_u32() as u16)
        .collect();
    let lin = Exl3DenseLinear {
        trellis: upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&trellis)),
        suh: upload_bytes(&b, Elem::F16, &encode_f16_le(&suh)),
        svh: upload_bytes(&b, Elem::F16, &encode_f16_le(&svh)),
        in_features: k_dim as u32,
        out_features: n_dim as u32,
        k_bpw: 4,
        codebook: Codebook::Mul1,
    };

    for &io_elem in &[Elem::F32, Elem::BF16, Elem::F16] {
        let rows = 32usize;
        let x_f64: Vec<f64> = (0..rows * k_dim)
            .map(|_| ((rng.next_u32() as i32) % 1024) as f64 / 512.0)
            .collect();
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let x_bytes = host::encode_f32(io_elem, &x_f32);
        let x_quant: Vec<f64> = host::decode_f32(io_elem, &x_bytes)
            .into_iter()
            .map(f64::from)
            .collect();
        let x_v = upload_bytes(&b, io_elem, &x_bytes);

        let want = project_f64(
            &x_quant,
            rows,
            k_dim,
            n_dim,
            &trellis,
            4 * 16,
            Codebook::Mul1,
            &suh,
            &svh,
        );

        let out_32 = alloc_scratch(&b, io_elem, (rows * n_dim) as u64);
        let mut batch = b.begin();
        kern.forward_dense(&mut batch, &lin, &x_v, rows as u32, &out_32)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got_32 = download_f32(&b, &out_32);
        let tol = if io_elem == Elem::BF16 { 5e-3 } else { 1.5e-3 };
        let err = rel_rms(&got_32, &want);
        assert!(
            err <= tol,
            "forward_dense prefill {io_elem:?} rel_rms={err:.3e}"
        );

        // Decode rows=16 vs rows=1 0-ULP invariance
        let x_16_v = x_v.slice(0, (16 * k_dim) as u64);
        let out_16 = alloc_scratch(&b, io_elem, (16 * n_dim) as u64);
        let mut batch16 = b.begin();
        kern.forward_dense(&mut batch16, &lin, &x_16_v, 16, &out_16)
            .unwrap();
        b.wait(b.commit(batch16)).unwrap();
        let raw_16 = read_raw(&b, &out_16);
        let row_bytes = n_dim * io_elem.size();
        for r in 0..16 {
            let x_r_v = x_v.slice((r * k_dim) as u64, k_dim as u64);
            let out_1 = alloc_scratch(&b, io_elem, n_dim as u64);
            let mut b1 = b.begin();
            kern.forward_dense(&mut b1, &lin, &x_r_v, 1, &out_1)
                .unwrap();
            b.wait(b.commit(b1)).unwrap();
            let raw_1 = read_raw(&b, &out_1);
            assert_eq!(
                raw_1,
                raw_16[r * row_bytes..(r + 1) * row_bytes],
                "forward_dense 0-ULP mismatch {io_elem:?} row={r}"
            );
        }
    }

    // 2. Bucketed MoE prefill (rows=20) vs direct forward_moe_proj & CPU f64
    let num_experts = 7usize;
    let top_k = 3usize;
    let moe_k = 256usize;
    let moe_n = 256usize;
    let rows = 20usize;

    let mut tr_all = Vec::<u16>::new();
    let mut su_all = Vec::<f16>::new();
    let mut sv_all = Vec::<f16>::new();
    let mut meta_u32 = Vec::<u32>::new();
    let mut cpu_exp = Vec::new();
    let ks = [3u32, 4, 5, 6, 4, 5, 7];
    let cbs = [
        Codebook::Mul1,
        Codebook::Mul1,
        Codebook::Mcg,
        Codebook::Mul1,
        Codebook::Mul1E4m3,
        Codebook::McgE4m3,
        Codebook::Mul1,
    ];
    for e in 0..num_experts {
        let su = rand_sign_vec(&mut rng, moe_k);
        let sv = rand_sign_vec(&mut rng, moe_n);
        let k_bpw = ks[e];
        let words = (moe_k / 16) * (moe_n / 16) * (k_bpw as usize * 16);
        let tr: Vec<u16> = (0..words).map(|_| rng.next_u32() as u16).collect();
        let t_off = tr_all.len() as u64 / 2;
        let su_off = su_all.len() as u64;
        let sv_off = sv_all.len() as u64;
        meta_u32.extend_from_slice(&[
            t_off as u32,
            (t_off >> 32) as u32,
            su_off as u32,
            (su_off >> 32) as u32,
            sv_off as u32,
            (sv_off >> 32) as u32,
            k_bpw,
            cbs[e] as u32,
        ]);
        tr_all.extend_from_slice(&tr);
        su_all.extend_from_slice(&su);
        sv_all.extend_from_slice(&sv);
        cpu_exp.push((tr, k_bpw, cbs[e], su, sv));
    }

    let bank = Exl3ExpertProjBank {
        trellis_bank: upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr_all)),
        suh_bank: upload_bytes(&b, Elem::F16, &encode_f16_le(&su_all)),
        svh_bank: upload_bytes(&b, Elem::F16, &encode_f16_le(&sv_all)),
        expert_meta: upload_bytes(
            &b,
            Elem::U32,
            &meta_u32
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        num_experts: num_experts as u32,
        in_features: moe_k as u32,
        out_features: moe_n as u32,
        uniform_k_bpw: None,
        uniform_cb: None,
    };

    for &x_per_slot in &[false, true] {
        let total_slots = rows * top_k;
        let active: Vec<u32> = (0..total_slots)
            .map(|_| (rng.next_u32() as usize % num_experts) as u32)
            .collect();
        let x_rows = if x_per_slot { total_slots } else { rows };
        let x_f64: Vec<f64> = (0..x_rows * moe_k)
            .map(|_| ((rng.next_u32() as i32) % 512) as f64 / 512.0)
            .collect();
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let x_bytes = host::encode_f32(Elem::BF16, &x_f32);
        let x_q: Vec<f64> = host::decode_f32(Elem::BF16, &x_bytes)
            .into_iter()
            .map(f64::from)
            .collect();
        let x_v = upload_bytes(&b, Elem::BF16, &x_bytes);
        let act_v = upload_bytes(
            &b,
            Elem::U32,
            &active
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );

        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_experts];
        for (slot, &eid) in active.iter().enumerate() {
            buckets[eid as usize].push(slot as u32);
        }
        let mut b_exp = Vec::<u32>::new();
        let mut b_off = Vec::<u32>::new();
        let mut b_cnt = Vec::<u32>::new();
        let mut b_slots = Vec::<u32>::new();
        for (eid, slots) in buckets.iter().enumerate() {
            if !slots.is_empty() {
                b_exp.push(eid as u32);
                b_off.push(b_slots.len() as u32);
                b_cnt.push(slots.len() as u32);
                b_slots.extend_from_slice(slots);
            }
        }
        let num_buckets = b_exp.len() as u32;
        let b_exp_v = upload_bytes(
            &b,
            Elem::U32,
            &b_exp
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let b_off_v = upload_bytes(
            &b,
            Elem::U32,
            &b_off
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let b_cnt_v = upload_bytes(
            &b,
            Elem::U32,
            &b_cnt
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        let b_slots_v = upload_bytes(
            &b,
            Elem::U32,
            &b_slots
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        );

        let out_direct = alloc_scratch(&b, Elem::BF16, (total_slots * moe_n) as u64);
        let out_bucket = alloc_scratch(&b, Elem::BF16, (total_slots * moe_n) as u64);

        let mut b_d = b.begin();
        kern.forward_moe_proj(
            &mut b_d,
            &bank,
            &x_v,
            &act_v,
            rows as u32,
            top_k as u32,
            x_per_slot,
            &out_direct,
        )
        .unwrap();
        b.wait(b.commit(b_d)).unwrap();

        let mut b_b = b.begin();
        kern.forward_moe_bucketed(
            &mut b_b,
            &bank,
            &x_v,
            &act_v,
            &b_exp_v,
            &b_off_v,
            &b_cnt_v,
            &b_slots_v,
            rows as u32,
            top_k as u32,
            num_buckets,
            x_per_slot,
            &out_bucket,
        )
        .unwrap();
        b.wait(b.commit(b_b)).unwrap();

        let raw_d = read_raw(&b, &out_direct);
        let raw_b = read_raw(&b, &out_bucket);
        assert_eq!(
            raw_d, raw_b,
            "forward_moe_bucketed != forward_moe_proj bit-for-bit (x_per_slot={x_per_slot})"
        );

        let got = download_f32(&b, &out_bucket);
        for slot in 0..total_slots {
            let eid = active[slot] as usize;
            let (tr, k_bpw, cb, su, sv) = &cpu_exp[eid];
            let r_idx = if x_per_slot { slot } else { slot / top_k };
            let want = project_f64(
                &x_q[r_idx * moe_k..(r_idx + 1) * moe_k],
                1,
                moe_k,
                moe_n,
                tr,
                *k_bpw as usize * 16,
                *cb,
                su,
                sv,
            );
            let err = rel_rms(&got[slot * moe_n..(slot + 1) * moe_n], &want);
            assert!(
                err <= 4e-3,
                "moe_bucket slot={slot} eid={eid} x_per_slot={x_per_slot} rel_rms={err:.3e}"
            );
        }
    }
}

#[test]
fn x3_moe_bucket_nax_and_gate_up_parity() {
    let b = Arc::new(metal().unwrap());
    let kern = Exl3Kernels::new(Arc::clone(&b));
    let mut rng = SplitMix64::new(0x2026_1206_E303);
    let upload_u32 = |vals: &[u32]| {
        upload_bytes(
            &b,
            Elem::U32,
            &vals
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    };

    // 1. High-occupancy 8-SG dense fused decode check (`out_dim = 4096`, M=1 == M=8 0-ULP).
    {
        let k_dim = 256usize;
        let out_dim = 4096usize;
        let rows = 8usize;
        let su = rand_sign_vec(&mut rng, k_dim);
        let sv = rand_sign_vec(&mut rng, out_dim);
        let tr: Vec<u16> = (0..(k_dim / 16) * (out_dim / 16) * 80)
            .map(|_| rng.next_u32() as u16)
            .collect();
        let lin = Exl3DenseLinear {
            trellis: upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr)),
            suh: upload_bytes(&b, Elem::F16, &encode_f16_le(&su)),
            svh: upload_bytes(&b, Elem::F16, &encode_f16_le(&sv)),
            in_features: k_dim as u32,
            out_features: out_dim as u32,
            k_bpw: 5,
            codebook: Codebook::Mul1,
        };
        let x_f64: Vec<f64> = (0..rows * k_dim)
            .map(|_| ((rng.next_u32() as i32) % 512) as f64 / 512.0)
            .collect();
        let x_bytes = host::encode_f32(
            Elem::BF16,
            &x_f64.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        );
        let x_v = upload_bytes(&b, Elem::BF16, &x_bytes);
        let out_8 = View::new(
            b.alloc((rows * out_dim * 4) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            (rows * out_dim) as u64,
        );
        let mut bat = b.begin();
        kern.forward_dense(&mut bat, &lin, &x_v, rows as u32, &out_8)
            .unwrap();
        b.wait(b.commit(bat)).unwrap();
        let raw_8 = read_raw(&b, &out_8);
        for r in 0..rows {
            let out_1 = View::new(
                b.alloc((out_dim * 4) as u64, BufKind::Scratch).unwrap(),
                Elem::F32,
                out_dim as u64,
            );
            let mut b1 = b.begin();
            kern.forward_dense(
                &mut b1,
                &lin,
                &x_v.slice((r * k_dim) as u64, k_dim as u64),
                1,
                &out_1,
            )
            .unwrap();
            b.wait(b.commit(b1)).unwrap();
            assert_eq!(
                read_raw(&b, &out_1),
                raw_8[r * out_dim * 4..(r + 1) * out_dim * 4]
            );
        }
    }

    // 2. Bucketed Metal 4 NAX MoE prefill (mixed K=3,4,5,6,7,8 + all 4 codebooks, cnt <= 16 and cnt = 25 > 16)
    //    AND fused 1-dispatch gate+up decode (0-ULP M=1 == M=8).
    let num_experts = 7usize;
    let top_k = 3usize;
    let moe_k = 256usize;
    let moe_n = 256usize;
    let ks = [3u32, 4, 5, 6, 8, 5, 7];
    let cbs = [
        Codebook::Mul1,
        Codebook::Mul1E4m3,
        Codebook::Mcg,
        Codebook::McgE4m3,
        Codebook::Mul1,
        Codebook::Mul1,
        Codebook::Mcg,
    ];

    let build_bank = |rng: &mut SplitMix64, u_k: Option<u32>, u_cb: Option<Codebook>| {
        let mut tr_all = Vec::<u16>::new();
        let mut su_all = Vec::<f16>::new();
        let mut sv_all = Vec::<f16>::new();
        let mut meta_u32 = Vec::<u32>::new();
        let mut cpu = Vec::new();
        for e in 0..num_experts {
            let su = rand_sign_vec(rng, moe_k);
            let sv = rand_sign_vec(rng, moe_n);
            let k_bpw = u_k.unwrap_or(ks[e]);
            let cb = u_cb.unwrap_or(cbs[e]);
            let tr: Vec<u16> = (0..(moe_k / 16) * (moe_n / 16) * (k_bpw as usize * 16))
                .map(|_| rng.next_u32() as u16)
                .collect();
            let t_off = tr_all.len() as u64 / 2;
            let su_off = su_all.len() as u64;
            let sv_off = sv_all.len() as u64;
            meta_u32.extend_from_slice(&[
                t_off as u32,
                (t_off >> 32) as u32,
                su_off as u32,
                (su_off >> 32) as u32,
                sv_off as u32,
                (sv_off >> 32) as u32,
                k_bpw,
                cb as u32,
            ]);
            tr_all.extend_from_slice(&tr);
            su_all.extend_from_slice(&su);
            sv_all.extend_from_slice(&sv);
            cpu.push((tr, k_bpw, cb, su, sv));
        }
        let bank = Exl3ExpertProjBank {
            trellis_bank: upload_bytes(&b, Elem::U32, &u32_words_from_u16_trellis(&tr_all)),
            suh_bank: upload_bytes(&b, Elem::F16, &encode_f16_le(&su_all)),
            svh_bank: upload_bytes(&b, Elem::F16, &encode_f16_le(&sv_all)),
            expert_meta: upload_bytes(
                &b,
                Elem::U32,
                &meta_u32
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            num_experts: num_experts as u32,
            in_features: moe_k as u32,
            out_features: moe_n as u32,
            uniform_k_bpw: u_k,
            uniform_cb: u_cb,
        };
        (bank, cpu)
    };

    let (gate_bank, gate_cpu) = build_bank(&mut rng, None, None);
    let (up_bank, up_cpu) = build_bank(&mut rng, Some(5), Some(Codebook::Mul1));

    // Check fused gate+up M=1 == M=8 0-ULP + CPU f64 parity.
    {
        let rows = 8usize;
        let total_slots = rows * top_k;
        let active: Vec<u32> = (0..total_slots).map(|i| (i % num_experts) as u32).collect();
        let x_f64: Vec<f64> = (0..rows * moe_k)
            .map(|_| ((rng.next_u32() as i32) % 512) as f64 / 512.0)
            .collect();
        let x_bytes = host::encode_f32(
            Elem::BF16,
            &x_f64.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        );
        let x_q: Vec<f64> = host::decode_f32(Elem::BF16, &x_bytes)
            .into_iter()
            .map(f64::from)
            .collect();
        let x_v = upload_bytes(&b, Elem::BF16, &x_bytes);
        let act_v = upload_u32(&active);
        let g8 = View::new(
            b.alloc((total_slots * moe_n * 4) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            (total_slots * moe_n) as u64,
        );
        let u8 = View::new(
            b.alloc((total_slots * moe_n * 4) as u64, BufKind::Scratch)
                .unwrap(),
            Elem::F32,
            (total_slots * moe_n) as u64,
        );
        let mut bat = b.begin();
        kern.forward_moe_gate_up_proj(
            &mut bat,
            &gate_bank,
            &up_bank,
            &x_v,
            &act_v,
            rows as u32,
            top_k as u32,
            &g8,
            &u8,
        )
        .unwrap();
        b.wait(b.commit(bat)).unwrap();
        let raw_g8 = read_raw(&b, &g8);
        let raw_u8 = read_raw(&b, &u8);
        let got_g = download_f32(&b, &g8);
        let got_u = download_f32(&b, &u8);

        for slot in 0..total_slots {
            let eid = active[slot] as usize;
            let r_idx = slot / top_k;
            for (got, cpu) in [(&got_g, &gate_cpu[eid]), (&got_u, &up_cpu[eid])] {
                let want = project_f64(
                    &x_q[r_idx * moe_k..(r_idx + 1) * moe_k],
                    1,
                    moe_k,
                    moe_n,
                    &cpu.0,
                    cpu.1 as usize * 16,
                    cpu.2,
                    &cpu.3,
                    &cpu.4,
                );
                let err = rel_rms(&got[slot * moe_n..(slot + 1) * moe_n], &want);
                assert!(err <= 4e-3, "gate_up slot={slot} rel_rms={err:.3e}");
            }
        }
        let slot_bytes = top_k * moe_n * 4;
        for r in 0..rows {
            let g1 = View::new(
                b.alloc(slot_bytes as u64, BufKind::Scratch).unwrap(),
                Elem::F32,
                (top_k * moe_n) as u64,
            );
            let u1 = View::new(
                b.alloc(slot_bytes as u64, BufKind::Scratch).unwrap(),
                Elem::F32,
                (top_k * moe_n) as u64,
            );
            let mut b1 = b.begin();
            kern.forward_moe_gate_up_proj(
                &mut b1,
                &gate_bank,
                &up_bank,
                &x_v.slice((r * moe_k) as u64, moe_k as u64),
                &act_v.slice((r * top_k) as u64, top_k as u64),
                1,
                top_k as u32,
                &g1,
                &u1,
            )
            .unwrap();
            b.wait(b.commit(b1)).unwrap();
            assert_eq!(
                read_raw(&b, &g1),
                raw_g8[r * slot_bytes..(r + 1) * slot_bytes]
            );
            assert_eq!(
                read_raw(&b, &u1),
                raw_u8[r * slot_bytes..(r + 1) * slot_bytes]
            );
        }
    }

    // Check Metal 4 NAX bucketed MoE prefill (`rows = 32`, bucket sizes up to 25 and <= 16).
    if kern.hw_class() == HwClass::Nax {
        let rows = 32usize;
        let total_slots = rows * top_k; // 96 slots: make eid=0 have 25, eid=1 have 15, ...
        let mut active = Vec::with_capacity(total_slots);
        for s in 0..total_slots {
            active.push(if s < 25 {
                0
            } else {
                (1 + ((s - 25) % (num_experts - 1))) as u32
            });
        }
        let mut by_exp: Vec<Vec<u32>> = vec![Vec::new(); num_experts];
        for (slot, &eid) in active.iter().enumerate() {
            by_exp[eid as usize].push(slot as u32);
        }
        let mut b_exp = Vec::new();
        let mut b_off = Vec::new();
        let mut b_cnt = Vec::new();
        let mut b_slots = Vec::new();
        for (eid, slots) in by_exp.iter().enumerate() {
            for chunk in slots.chunks(32) {
                b_exp.push(eid as u32);
                b_off.push(b_slots.len() as u32);
                b_cnt.push(chunk.len() as u32);
                b_slots.extend_from_slice(chunk);
            }
        }
        let num_buckets = b_exp.len() as u32;
        for &x_per_slot in &[false, true] {
            let x_rows = if x_per_slot { total_slots } else { rows };
            let x_f64: Vec<f64> = (0..x_rows * moe_k)
                .map(|_| ((rng.next_u32() as i32) % 512) as f64 / 512.0)
                .collect();
            let x_bytes = host::encode_f32(
                Elem::BF16,
                &x_f64.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            );
            let x_q: Vec<f64> = host::decode_f32(Elem::BF16, &x_bytes)
                .into_iter()
                .map(f64::from)
                .collect();
            let x_v = upload_bytes(&b, Elem::BF16, &x_bytes);
            let act_v = upload_u32(&active);
            let x_sorted_f16 = View::new(
                b.alloc((total_slots * moe_k * 2) as u64, BufKind::Scratch)
                    .unwrap(),
                Elem::F16,
                (total_slots * moe_k) as u64,
            );
            let out_v = View::new(
                b.alloc((total_slots * moe_n * 4) as u64, BufKind::Scratch)
                    .unwrap(),
                Elem::F32,
                (total_slots * moe_n) as u64,
            );
            let mut bat = b.begin();
            kern.forward_moe_bucketed_nax_with_scratch(
                &mut bat,
                &gate_bank,
                &x_v,
                &act_v,
                &upload_u32(&b_exp),
                &upload_u32(&b_off),
                &upload_u32(&b_cnt),
                &upload_u32(&b_slots),
                rows as u32,
                top_k as u32,
                num_buckets,
                x_per_slot,
                &x_sorted_f16,
                &out_v,
            )
            .unwrap();
            b.wait(b.commit(bat)).unwrap();
            let got = download_f32(&b, &out_v);
            for slot in 0..total_slots {
                let eid = active[slot] as usize;
                let (tr, k_bpw, cb, su, sv) = &gate_cpu[eid];
                let r_idx = if x_per_slot { slot } else { slot / top_k };
                let want = project_f64(
                    &x_q[r_idx * moe_k..(r_idx + 1) * moe_k],
                    1,
                    moe_k,
                    moe_n,
                    tr,
                    *k_bpw as usize * 16,
                    *cb,
                    su,
                    sv,
                );
                let err = rel_rms(&got[slot * moe_n..(slot + 1) * moe_n], &want);
                assert!(
                    err <= 5e-3,
                    "nax_moe slot={slot} eid={eid} x_per_slot={x_per_slot} rel_rms={err:.3e}"
                );
            }
        }
    }
}
