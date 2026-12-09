//! Track 2A: Double-narrow `int8 x int8 -> int32` Direct-L1 Metal 4 NAX prefill parity & bench.
//!
//! Tests both:
//!   1. Streaming TG-alias (`hrnax_dl1_run_i8_nax_tile`, `<= 16 KiB` TG SRAM, 0 extra scratch).
//!   2. Decode-once `int8_t` scratch + `hrnax_moe_i8_direct_tile`.
//!   3. `split_moe_prefill_i8_nax` on 3-tier (`[T8, T6, dl1_4b]`) and 4-tier (`[T8, T6, dl1_4b, dl1_3b]`)
//!      split banks (`<= 1e-3` rel RMS vs `f64` oracle and `<= 1e-4` vs `int8`-act reference).

mod common;

use std::time::Instant;

use gpu_rt::{Arg, Backend, Elem, Instance, KernelDef, Lang, Launch, MetalBackend, TemplateValue};
use hrnax_kernels::{HwClass, defs};
use hrnax_ref::{
    BaseExpertCodec, SplitMix64, dl1_lut_bytes, encode_f16_le, f16_round_f64, pack_i4_le,
    pack_t6_le, quantize_row_i4, quantize_row_i8, quantize_row_t6, unpack_dl1_row_i8,
};

const WARMUP: usize = 3;
const ITERS: usize = 20;

const MOE_I8_HELPERS_MSL: &str = include_str!("../msl/moe_i8_nax_helpers.metal");
const DL1_NAX_HELPERS_MSL: &str = include_str!("../msl/dl1_nax_helpers.metal");

fn def_dl1_i8_stream() -> KernelDef {
    KernelDef {
        name: "dl1_i8_nax_stream_test",
        lang: Lang::Msl,
        header: format!("{MOE_I8_HELPERS_MSL}\n{DL1_NAX_HELPERS_MSL}"),
        body: r#"
constexpr int TK = 64;
constexpr int TG_WORDS = (TM * TN >= 2048) ? (TM * TN) : 2048;
threadgroup int32_t tg[TG_WORDS];

const int m0 = int(threadgroup_position_in_grid.x) * TM;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}
const int rows_e = min(TM, m_dim - m0);
const uint tid = thread_index_in_threadgroup;
device int8_t* xi_raw =
    reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8 + ulong(m0) * ulong(k_dim)));
device float* out_tile = out + ulong(m0) * ulong(n_dim);
const device float* sx_tile = sx + ulong(m0);

if constexpr (TM == 64) {
  if (rows_e <= 16) {
    hrnax_dl1_run_i8_nax_tile<16, TN, TK, NSG, T4_CODEC>(
        xi_raw, w, dl1_lut, out_tile, s, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
  } else if (rows_e <= 32) {
    hrnax_dl1_run_i8_nax_tile<32, TN, TK, NSG, T4_CODEC>(
        xi_raw, w, dl1_lut, out_tile, s, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
  } else {
    hrnax_dl1_run_i8_nax_tile<64, TN, TK, NSG, T4_CODEC>(
        xi_raw, w, dl1_lut, out_tile, s, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
  }
} else {
  hrnax_dl1_run_i8_nax_tile<TM, TN, TK, NSG, T4_CODEC>(
      xi_raw, w, dl1_lut, out_tile, s, sx_tile, n0, rows_e, n_dim, k_dim, tg, tid);
}
"#
        .into(),
        inputs: vec!["x_i8", "sx", "w", "dl1_lut", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

fn def_dl1_unpack_i8() -> KernelDef {
    defs::dl1_dequant_i8()
}

fn def_dl1_i8_direct_tile() -> KernelDef {
    KernelDef {
        name: "dl1_i8_direct_tile_test",
        lang: Lang::Msl,
        header: MOE_I8_HELPERS_MSL.into(),
        body: r#"
threadgroup int32_t tg[TM * TN];

const int m0 = int(threadgroup_position_in_grid.x) * TM;
const int n0 = int(threadgroup_position_in_grid.y) * TN;
if (m0 >= m_dim || n0 >= n_dim) {
  return;
}
const int rows_e = min(TM, m_dim - m0);
const uint tid = thread_index_in_threadgroup;
device int8_t* xi_raw =
    reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(x_i8 + ulong(m0) * ulong(k_dim)));
device int8_t* w_raw = reinterpret_cast<device int8_t*>(const_cast<device uint8_t*>(w_i8));
device float* out_tile = out + ulong(m0) * ulong(n_dim);
const device float* sx_tile = sx + ulong(m0);

using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
TB B(w_raw, dextents<int32_t, 2>(k_dim, n_dim));
if constexpr (TM == 64) {
  if (rows_e <= 16) {
    hrnax_moe_i8_direct_tile<16, TN, NSG>(
        xi_raw, B, out_tile, s, sx_tile, c_zero, n0, n_dim, k_dim, rows_e, tg, tid);
  } else if (rows_e <= 32) {
    hrnax_moe_i8_direct_tile<32, TN, NSG>(
        xi_raw, B, out_tile, s, sx_tile, c_zero, n0, n_dim, k_dim, rows_e, tg, tid);
  } else {
    hrnax_moe_i8_direct_tile<64, TN, NSG>(
        xi_raw, B, out_tile, s, sx_tile, c_zero, n0, n_dim, k_dim, rows_e, tg, tid);
  }
} else {
  hrnax_moe_i8_direct_tile<TM, TN, NSG>(
      xi_raw, B, out_tile, s, sx_tile, c_zero, n0, n_dim, k_dim, rows_e, tg, tid);
}
"#
        .into(),
        inputs: vec![
            "x_i8", "sx", "c_zero", "w_i8", "s", "m_dim", "n_dim", "k_dim",
        ],
        outputs: vec!["out"],
    }
}

fn rand_bytes(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for c in out.chunks_mut(8) {
        let v = rng.next_u64().to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
    out
}

fn rand_scales_f64(rng: &mut SplitMix64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| f16_round_f64(0.01 + rng.uniform_f64() * 0.05))
        .collect()
}

fn rand_dl1_lut(rng: &mut SplitMix64, bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|_| ((rng.next_u64() % 255) as i64 - 127) as i8 as u8)
        .collect()
}

fn read_circ_bits(bytes: &[u8], start_bit: usize, width: usize) -> usize {
    let total_bits = bytes.len() * 8;
    let mut val = 0usize;
    for b in 0..width {
        let bit_idx = (start_bit + b) % total_bits;
        let bit = (bytes[bit_idx >> 3] >> (bit_idx & 7)) & 1;
        val |= (bit as usize) << b;
    }
    val
}

fn unpack_dl1_i8_cpu(
    raw: &[u8],
    lut: &[u8],
    n: usize,
    k: usize,
    b_bits: usize,
    v_w: usize,
    l_bits: usize,
) -> Vec<i8> {
    let row_bytes = k * b_bits / 8;
    let blk256_bytes = 32 * b_bits;
    let n_bits_blk = 256 * b_bits;
    let fresh_step = v_w * b_bits;
    let steps_per_blk = 256 / v_w;
    let mut out = vec![0i8; n * k];
    for ni in 0..n {
        for blk in 0..(k / 256) {
            let bs = &raw
                [ni * row_bytes + blk * blk256_bytes..ni * row_bytes + (blk + 1) * blk256_bytes];
            for st in 0..steps_per_blk {
                let start = ((st + 1) * fresh_step + n_bits_blk - l_bits) % n_bits_blk;
                let q = read_circ_bits(bs, start, l_bits);
                for vi in 0..v_w {
                    out[ni * k + blk * 256 + st * v_w + vi] = lut[q * v_w + vi] as i8;
                }
            }
        }
    }
    out
}

fn quantize_x_i8(x_f32: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let mut x_i8 = vec![0u8; rows * k];
    let mut x_u8 = vec![0u8; rows * k];
    let mut sx = vec![0.0f32; rows];
    let mut c_sorted = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &x_f32[r * k..(r + 1) * k];
        let mut amax = 0.0f32;
        for &v in row {
            amax = amax.max(v.abs());
        }
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        sx[r] = s;
        let mut qsum = 0i32;
        for c in 0..k {
            let q = (row[c] / s).round().clamp(-127.0, 127.0) as i32;
            qsum += q;
            x_i8[r * k + c] = (q as i8) as u8;
            x_u8[r * k + c] = (q + 128) as u8;
        }
        c_sorted[r] = 0.5 * (qsum as f32) * s;
    }
    (x_i8, x_u8, sx, c_sorted)
}

#[test]
fn dl1_i8_nax_streaming_and_decode_once_parity() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    if k_nax.hw_class() != HwClass::Nax {
        eprintln!("skipping DL1 i8 NAX parity on non-NAX GPU");
        return;
    }

    let def_stream = def_dl1_i8_stream();
    let def_deq = def_dl1_unpack_i8();
    let def_dir = def_dl1_i8_direct_tile();
    let mut rng = SplitMix64::new(0xD118_0001);

    let (m, k, n) = (128usize, 512usize, 128usize);
    let x_f32 = common::rand_normal_f32(&mut rng, m * k, 0.5);
    let (x_i8, _, sx, _) = quantize_x_i8(&x_f32, m, k);
    let c_zero = vec![0.0f32; m];
    let s_f64 = rand_scales_f64(&mut rng, n);
    let lut_bytes = rand_dl1_lut(&mut rng, 8192);

    let x_i8_v = common::upload_bytes(&b, Elem::U8, &x_i8);
    let sx_v = common::upload_f32(&b, Elem::F32, &sx);
    let c_zero_v = common::upload_f32(&b, Elem::F32, &c_zero);
    let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_f64));
    let _ = lut_bytes;

    let codecs = [
        BaseExpertCodec::Dl1_4b,
        BaseExpertCodec::Dl1_3b,
        BaseExpertCodec::Dl1_2b,
        BaseExpertCodec::Dl1_2p5b,
        BaseExpertCodec::Dl1_3bFast,
        BaseExpertCodec::Dl1_3p5b,
        BaseExpertCodec::Dl1_4bT12,
        BaseExpertCodec::Dl1_4bL13,
        BaseExpertCodec::Dl1_4p5b,
    ];

    for codec in codecs {
        let t4_codec = codec.kernel_id();
        let name = codec.name();
        let rb = codec.row_bytes(k as u64) as usize;
        let raw = rand_bytes(&mut rng, n * rb);
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);
        let lut_raw = dl1_lut_bytes(codec).expect("lut");
        let lut_v = common::upload_bytes(&b, Elem::U8, lut_raw);
        let mut q_i8 = Vec::with_capacity(n * k);
        for ni in 0..n {
            q_i8.extend_from_slice(&unpack_dl1_row_i8(codec, &raw[ni * rb..(ni + 1) * rb], k));
        }

        let mut want = vec![0.0f64; m * n];
        for mi in 0..m {
            let sxm = f64::from(sx[mi]);
            for ni in 0..n {
                let mut acc = 0i64;
                for ki in 0..k {
                    acc += i64::from(x_i8[mi * k + ki] as i8) * i64::from(q_i8[ni * k + ki]);
                }
                want[mi * n + ni] = s_f64[ni] * (acc as f64) * sxm;
            }
        }

        let out_stream_v = common::alloc_out(&b, Elem::F32, m * n);
        let scratch_i8_v = common::alloc_out(&b, Elem::U8, n * k);
        let out_dir_v = common::alloc_out(&b, Elem::F32, m * n);

        let pipe_stream = b
            .pipeline(
                &def_stream,
                &Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(64)),
                        ("TN", TemplateValue::Int(64)),
                        ("NSG", TemplateValue::Int(4)),
                        ("T4_CODEC", TemplateValue::Int(t4_codec)),
                    ],
                    inputs: &[
                        (Elem::U8, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .expect("compile dl1_i8_nax_stream_test");
        let pipe_deq = b
            .pipeline(
                &def_deq,
                &Instance {
                    templates: &[("T4_CODEC", TemplateValue::Int(t4_codec))],
                    inputs: &[
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::U8],
                },
            )
            .expect("compile dl1_unpack_i8_scratch");
        let pipe_dir = b
            .pipeline(
                &def_dir,
                &Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(64)),
                        ("TN", TemplateValue::Int(64)),
                        ("NSG", TemplateValue::Int(4)),
                    ],
                    inputs: &[
                        (Elem::U8, false),
                        (Elem::F32, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .expect("compile dl1_i8_direct_tile_test");

        let mut batch = b.begin();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &pipe_stream,
                inputs: &[
                    Arg::Buf(&x_i8_v),
                    Arg::Buf(&sx_v),
                    Arg::Buf(&w_v),
                    Arg::Buf(&lut_v),
                    Arg::Buf(&s_v),
                    Arg::scalar_i32(m as i32),
                    Arg::scalar_i32(n as i32),
                    Arg::scalar_i32(k as i32),
                ],
                outputs: &[&out_stream_v],
                grid: [(m as u32).div_ceil(64) * 128, (n as u32).div_ceil(64), 1],
                group: [128, 1, 1],
            },
        )
        .unwrap();
        let gx = (k as u32 / 256) * 8;
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &pipe_deq,
                inputs: &[
                    Arg::Buf(&w_v),
                    Arg::Buf(&lut_v),
                    Arg::scalar_i32(n as i32),
                    Arg::scalar_i32(k as i32),
                ],
                outputs: &[&scratch_i8_v],
                grid: [gx, n as u32, 1],
                group: [gx.min(128), 1, 1],
            },
        )
        .unwrap();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &pipe_dir,
                inputs: &[
                    Arg::Buf(&x_i8_v),
                    Arg::Buf(&sx_v),
                    Arg::Buf(&c_zero_v),
                    Arg::Buf(&scratch_i8_v),
                    Arg::Buf(&s_v),
                    Arg::scalar_i32(m as i32),
                    Arg::scalar_i32(n as i32),
                    Arg::scalar_i32(k as i32),
                ],
                outputs: &[&out_dir_v],
                grid: [(m as u32).div_ceil(64) * 128, (n as u32).div_ceil(64), 1],
                group: [128, 1, 1],
            },
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let got_stream = common::read_f32(&b, &out_stream_v);
        let got_dir = common::read_f32(&b, &out_dir_v);
        let dir_f64: Vec<f64> = got_dir.iter().map(|&v| f64::from(v)).collect();

        let rel_stream = common::rel_rms(&got_stream, &want);
        let rel_dir = common::rel_rms(&got_dir, &want);
        let rel_vs_ref = common::rel_rms(&got_stream, &dir_f64);
        assert!(
            rel_stream <= 1e-3,
            "{name} streaming TG-alias rel_rms={rel_stream:.3e} > 1e-3"
        );
        assert!(
            rel_dir <= 1e-3,
            "{name} decode-once rel_rms={rel_dir:.3e} > 1e-3"
        );
        assert!(
            rel_vs_ref <= 1e-4,
            "{name} streaming vs decode-once rel_rms={rel_vs_ref:.3e} > 1e-4"
        );
    }
}

#[test]
fn dl1_i8_nax_3tier_and_4tier_split_parity() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    if k_nax.hw_class() != HwClass::Nax {
        eprintln!("skipping split DL1 i8 NAX parity on non-NAX GPU");
        return;
    }

    let mut rng = SplitMix64::new(0xD118_0002);
    let (k, n) = (512usize, 256usize);
    let rows_per_exp = 32usize;

    for &(name, counts, t4_codec, t3_codec) in &[
        ("3-tier [T8,T6,dl1_4b]", [2u32, 2, 4, 0], 1i32, 0i32),
        ("4-tier [T8,T6,dl1_4b,dl1_3b]", [2u32, 2, 2, 2], 1i32, 2i32),
    ] {
        let total_e: u32 = counts.iter().sum();
        let nslots = (total_e as usize) * rows_per_exp;
        let x_f32 = common::rand_normal_f32(&mut rng, nslots * k, 0.45);
        let (x_i8, x_u8, sx, c_sorted) = quantize_x_i8(&x_f32, nslots, k);

        let lut4 = rand_dl1_lut(&mut rng, 8192);
        let lut3 = rand_dl1_lut(&mut rng, 8192);

        let mut w8 = Vec::new();
        let mut w6h = Vec::new();
        let mut w6l = Vec::new();
        let mut w4 = Vec::new();
        let mut w3 = Vec::new();
        let mut s_all = Vec::new();
        let mut q_i8_all = Vec::with_capacity((total_e as usize) * n * k);
        let mut is_dl1_exp = Vec::with_capacity(total_e as usize);

        for e in 0..total_e {
            if e < counts[0] {
                let w_e: Vec<f64> = (0..n * k).map(|_| rng.normal_f64() * 0.2).collect();
                let (q, sc) = quantize_row_i8(&w_e, n, k);
                w8.extend(q.iter().map(|&v| v as u8));
                s_all.extend(sc.iter().map(|&v| f16_round_f64(f64::from(v))));
                q_i8_all.extend_from_slice(&q);
                is_dl1_exp.push(false);
            } else if e < counts[0] + counts[1] {
                let w_e: Vec<f64> = (0..n * k).map(|_| rng.normal_f64() * 0.2).collect();
                let (qh, ql, sc) = quantize_row_t6(&w_e, n, k);
                let (hi, lo) = pack_t6_le(&qh, &ql);
                w6h.extend_from_slice(&hi);
                w6l.extend_from_slice(&lo);
                s_all.extend(sc.iter().map(|&v| f16_round_f64(f64::from(v))));
                for i in 0..n * k {
                    q_i8_all.push((qh[i] as i32 * 4 + ql[i] as i32) as i8);
                }
                is_dl1_exp.push(false);
            } else if e < counts[0] + counts[1] + counts[2] {
                let raw = rand_bytes(&mut rng, n * k * 4 / 8);
                let sc = rand_scales_f64(&mut rng, n);
                w4.extend_from_slice(&raw);
                s_all.extend_from_slice(&sc);
                q_i8_all.extend_from_slice(&unpack_dl1_i8_cpu(&raw, &lut4, n, k, 4, 2, 12));
                is_dl1_exp.push(true);
            } else {
                let raw = rand_bytes(&mut rng, n * k * 3 / 8);
                let sc = rand_scales_f64(&mut rng, n);
                w3.extend_from_slice(&raw);
                s_all.extend_from_slice(&sc);
                q_i8_all.extend_from_slice(&unpack_dl1_i8_cpu(&raw, &lut3, n, k, 3, 2, 12));
                is_dl1_exp.push(true);
            }
        }

        let tile_exp: Vec<u32> = (0..total_e).collect();
        let tile_off: Vec<u32> = (0..total_e).map(|e| e * rows_per_exp as u32).collect();
        let tile_len = vec![rows_per_exp as u32; total_e as usize];

        let mut want_f64 = vec![0.0f64; nslots * n];
        let mut ref_f32_i8_act = vec![0.0f64; nslots * n];
        for e in 0..total_e as usize {
            let row0 = e * rows_per_exp;
            for r in 0..rows_per_exp {
                let m = row0 + r;
                let sxm = sx[m];
                let cm = c_sorted[m];
                for ni in 0..n {
                    let mut acc = 0i32;
                    for ki in 0..k {
                        let xv = i32::from(x_i8[m * k + ki] as i8);
                        let wv = i32::from(q_i8_all[e * n * k + ni * k + ki]);
                        acc += xv * wv;
                    }
                    let sv = s_all[e * n + ni];
                    if is_dl1_exp[e] {
                        want_f64[m * n + ni] = sv * (f64::from(acc) * f64::from(sxm));
                        ref_f32_i8_act[m * n + ni] = f64::from((sv as f32) * (acc as f32 * sxm));
                    } else {
                        want_f64[m * n + ni] =
                            sv * (f64::from(acc) * f64::from(sxm) + f64::from(cm));
                        ref_f32_i8_act[m * n + ni] =
                            f64::from((sv as f32) * (acc as f32 * sxm + cm));
                    }
                }
            }
        }

        let dummy = common::upload_bytes(&b, Elem::U8, &[0u8; 4]);
        let x_i8_v = common::upload_bytes(&b, Elem::U8, &x_i8);
        let x_u8_v = common::upload_bytes(&b, Elem::U8, &x_u8);
        let sx_v = common::upload_f32(&b, Elem::F32, &sx);
        let c_v = common::upload_f32(&b, Elem::F32, &c_sorted);
        let w8_v = common::upload_bytes(&b, Elem::U8, &w8);
        let w6h_v = common::upload_bytes(&b, Elem::U8, &w6h);
        let w6l_v = common::upload_bytes(&b, Elem::U8, &w6l);
        let w4_v = common::upload_bytes(&b, Elem::U8, &w4);
        let w3_v = if w3.is_empty() {
            &dummy
        } else {
            &common::upload_bytes(&b, Elem::U8, &w3)
        };
        let lut4_v = common::upload_bytes(&b, Elem::U8, &lut4);
        let lut3_v = common::upload_bytes(&b, Elem::U8, &lut3);
        let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_all));
        let te_v = common::upload_u32(&b, &tile_exp);
        let to_v = common::upload_u32(&b, &tile_off);
        let tl_v = common::upload_u32(&b, &tile_len);
        let out_v = common::alloc_out(&b, Elem::F32, nslots * n);

        let pipe = b
            .pipeline(
                &defs::split_moe_prefill_i8_nax(),
                &Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(64)),
                        ("TN", TemplateValue::Int(64)),
                        ("NSG", TemplateValue::Int(4)),
                        ("HAS_T8", TemplateValue::Bool(counts[0] > 0)),
                        ("HAS_T6", TemplateValue::Bool(counts[1] > 0)),
                        ("HAS_T4", TemplateValue::Bool(counts[2] > 0)),
                        ("T4_CODEC", TemplateValue::Int(t4_codec)),
                        ("T3_CODEC", TemplateValue::Int(t3_codec)),
                        ("DL1_DECODE_ONCE", TemplateValue::Bool(false)),
                    ],
                    inputs: &[
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::F32, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::U32, false),
                        (Elem::U32, false),
                        (Elem::U32, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                        (Elem::U32, true),
                        (Elem::U32, true),
                        (Elem::U32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .expect("compile split_moe_prefill_i8_nax");

        let mut batch = b.begin();
        b.dispatch(
            &mut batch,
            &Launch {
                pipeline: &pipe,
                inputs: &[
                    Arg::Buf(&x_i8_v),
                    Arg::Buf(&x_u8_v),
                    Arg::Buf(&sx_v),
                    Arg::Buf(&c_v),
                    Arg::Buf(&w8_v),
                    Arg::Buf(&w6h_v),
                    Arg::Buf(&w6l_v),
                    Arg::Buf(&w4_v),
                    Arg::Buf(w3_v),
                    Arg::Buf(&lut4_v),
                    Arg::Buf(&lut3_v),
                    Arg::Buf(&s_v),
                    Arg::Buf(&te_v),
                    Arg::Buf(&to_v),
                    Arg::Buf(&tl_v),
                    Arg::scalar_i32(n as i32),
                    Arg::scalar_i32(k as i32),
                    Arg::scalar_u32(counts[0]),
                    Arg::scalar_u32(counts[1]),
                    Arg::scalar_u32(counts[2]),
                ],
                outputs: &[&out_v],
                grid: [total_e * 128, (n as u32).div_ceil(64), 1],
                group: [128, 1, 1],
            },
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();

        let got = common::read_f32(&b, &out_v);
        let rel_f64 = common::rel_rms(&got, &want_f64);
        let rel_i8_ref = common::rel_rms(&got, &ref_f32_i8_act);
        assert!(
            rel_f64 <= 1e-3,
            "{name} rel_rms vs f64 oracle = {rel_f64:.3e} > 1e-3"
        );
        assert!(
            rel_i8_ref <= 1e-4,
            "{name} rel_rms vs int8-act ref = {rel_i8_ref:.3e} > 1e-4"
        );
    }
    let _ = (pack_i4_le, quantize_row_i4);
}

fn time_fn<F: FnMut(&mut <MetalBackend as Backend>::Batch)>(
    b: &MetalBackend,
    mut run_once: F,
) -> f64 {
    for _ in 0..WARMUP {
        let mut batch = b.begin();
        run_once(&mut batch);
        b.wait(b.commit(batch)).unwrap();
    }
    let mut samples = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t0 = Instant::now();
        let mut batch = b.begin();
        run_once(&mut batch);
        b.wait(b.commit(batch)).unwrap();
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

#[test]
#[ignore = "Gate T2-A quiet-window M5 Max int8 x int8 -> int32 Direct-L1 NAX prefill bench"]
fn bench_dl1_i8_nax_m5() {
    let b = common::backend();
    let caps = b.caps();
    println!(
        "=== Gate T2-A — Direct-L1 int8 x int8 -> int32 Metal 4 NAX Prefill (M=2048, 2048->8192) ==="
    );
    println!(
        "Device: {} (arch={}, os={}.{}.{}, WARMUP={}, ITERS={})",
        caps.device_name,
        caps.arch_name,
        caps.os_version.0,
        caps.os_version.1,
        caps.os_version.2,
        WARMUP,
        ITERS
    );

    let (m, k, n) = (2048u32, 2048u32, 8192u32);
    let flops = 2.0 * f64::from(m) * f64::from(k) * f64::from(n);
    let mut rng = SplitMix64::new(0xD118_BE4C);

    let x_i8 = rand_bytes(&mut rng, (m * k) as usize);
    let sx = vec![0.01f32; m as usize];
    let c_zero = vec![0.0f32; m as usize];
    let s_f64 = rand_scales_f64(&mut rng, n as usize);
    let lut_bytes = rand_dl1_lut(&mut rng, 16384);

    let x_i8_v = common::upload_bytes(&b, Elem::U8, &x_i8);
    let sx_v = common::upload_f32(&b, Elem::F32, &sx);
    let c_zero_v = common::upload_f32(&b, Elem::F32, &c_zero);
    let s_v = common::upload_bytes(&b, Elem::F16, &encode_f16_le(&s_f64));
    let lut_v = common::upload_bytes(&b, Elem::U8, &lut_bytes);
    let scratch_i8_v = common::alloc_out(&b, Elem::U8, (n * k) as usize);
    let out_v = common::alloc_out(&b, Elem::F32, (m * n) as usize);

    let def_stream = def_dl1_i8_stream();
    let def_deq = def_dl1_unpack_i8();
    let def_dir = def_dl1_i8_direct_tile();

    let pipe_dir = b
        .pipeline(
            &def_dir,
            &Instance {
                templates: &[
                    ("TM", TemplateValue::Int(64)),
                    ("TN", TemplateValue::Int(64)),
                    ("NSG", TemplateValue::Int(4)),
                ],
                inputs: &[
                    (Elem::U8, false),
                    (Elem::F32, false),
                    (Elem::F32, false),
                    (Elem::U8, false),
                    (Elem::F16, false),
                    (Elem::I32, true),
                    (Elem::I32, true),
                    (Elem::I32, true),
                ],
                outputs: &[Elem::F32],
            },
        )
        .unwrap();

    for codec in [
        BaseExpertCodec::Dl1_4b,
        BaseExpertCodec::Dl1_3b,
        BaseExpertCodec::Dl1_3bFast,
        BaseExpertCodec::Dl1_2b,
        BaseExpertCodec::Dl1_2p5b,
        BaseExpertCodec::Dl1_3p5b,
        BaseExpertCodec::Dl1_4bL13,
        BaseExpertCodec::Dl1_4p5b,
    ] {
        let t4_codec = codec.kernel_id();
        let label = codec.name();
        let raw = rand_bytes(
            &mut rng,
            (n as usize) * (codec.row_bytes(u64::from(k)) as usize),
        );
        let w_v = common::upload_bytes(&b, Elem::U8, &raw);

        let pipe_stream = b
            .pipeline(
                &def_stream,
                &Instance {
                    templates: &[
                        ("TM", TemplateValue::Int(64)),
                        ("TN", TemplateValue::Int(64)),
                        ("NSG", TemplateValue::Int(4)),
                        ("T4_CODEC", TemplateValue::Int(t4_codec)),
                    ],
                    inputs: &[
                        (Elem::U8, false),
                        (Elem::F32, false),
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::F16, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::F32],
                },
            )
            .unwrap();
        let pipe_deq = b
            .pipeline(
                &def_deq,
                &Instance {
                    templates: &[("T4_CODEC", TemplateValue::Int(t4_codec))],
                    inputs: &[
                        (Elem::U8, false),
                        (Elem::U8, false),
                        (Elem::I32, true),
                        (Elem::I32, true),
                    ],
                    outputs: &[Elem::U8],
                },
            )
            .unwrap();

        let us_stream = time_fn(&b, |batch| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_stream,
                    inputs: &[
                        Arg::Buf(&x_i8_v),
                        Arg::Buf(&sx_v),
                        Arg::Buf(&w_v),
                        Arg::Buf(&lut_v),
                        Arg::Buf(&s_v),
                        Arg::scalar_i32(m as i32),
                        Arg::scalar_i32(n as i32),
                        Arg::scalar_i32(k as i32),
                    ],
                    outputs: &[&out_v],
                    grid: [m.div_ceil(64) * 128, n.div_ceil(64), 1],
                    group: [128, 1, 1],
                },
            )
            .unwrap();
        });
        let tops_stream = flops / us_stream / 1e6;

        let gx = (k / 256) * 8;
        let us_deq_only = time_fn(&b, |batch| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_deq,
                    inputs: &[
                        Arg::Buf(&w_v),
                        Arg::Buf(&lut_v),
                        Arg::scalar_i32(n as i32),
                        Arg::scalar_i32(k as i32),
                    ],
                    outputs: &[&scratch_i8_v],
                    grid: [gx, n, 1],
                    group: [gx.min(128), 1, 1],
                },
            )
            .unwrap();
        });

        let us_dir_total = time_fn(&b, |batch| {
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_deq,
                    inputs: &[
                        Arg::Buf(&w_v),
                        Arg::Buf(&lut_v),
                        Arg::scalar_i32(n as i32),
                        Arg::scalar_i32(k as i32),
                    ],
                    outputs: &[&scratch_i8_v],
                    grid: [gx, n, 1],
                    group: [gx.min(128), 1, 1],
                },
            )
            .unwrap();
            b.dispatch(
                batch,
                &Launch {
                    pipeline: &pipe_dir,
                    inputs: &[
                        Arg::Buf(&x_i8_v),
                        Arg::Buf(&sx_v),
                        Arg::Buf(&c_zero_v),
                        Arg::Buf(&scratch_i8_v),
                        Arg::Buf(&s_v),
                        Arg::scalar_i32(m as i32),
                        Arg::scalar_i32(n as i32),
                        Arg::scalar_i32(k as i32),
                    ],
                    outputs: &[&out_v],
                    grid: [m.div_ceil(64) * 128, n.div_ceil(64), 1],
                    group: [128, 1, 1],
                },
            )
            .unwrap();
        });
        let tops_dir = flops / us_dir_total / 1e6;

        println!(
            "  {label:28} | stream-TG-alias: {us_stream:7.1} us ({tops_stream:5.1} TOPS) | decode-once: {us_dir_total:7.1} us (deq {us_deq_only:5.1} us, {tops_dir:5.1} TOPS)"
        );
    }
}
