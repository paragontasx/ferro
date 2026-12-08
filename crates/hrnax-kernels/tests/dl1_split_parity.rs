//! Comprehensive GPU parity, strict `0-ULP M=1 == M=8` invariance, Metal 4 NAX prefill,
//! `HwClass::Simd` fallback, and Python bitstream cross-check tests for `Direct-L1` codecs
//! (`dl1_4b`, `dl1_3b`, `dl1_2b`) inside mixed `HrnaxSplitExpertBank` (`[n8, n6, n4]`).

#![cfg(target_os = "macos")]

mod common;

use gpu_rt::{Backend, Elem, MetalBackend};
use hrnax_kernels::{
    BaseExpertCodec, HrnaxRouted, HrnaxSplitExpertBank, HrnaxSplitProj, HwClass, Phase,
};
use hrnax_ref::{
    SplitMix64, encode_f16_le, f16_bits_to_f64, f16_round_f64, full_row_rotate_f64,
    matmul_dl1_row_f64, pack_t6_le, quantize_row_i8, quantize_row_t6, unpack_dl1_row_i8,
};

struct Dl1SplitOracle {
    hidden: usize,
    inter: usize,
    gu_counts: [u32; 4],
    dn_counts: [u32; 4],
    t4_codec: BaseExpertCodec,
    gu_w_q: Vec<f64>,
    gu_s: Vec<f64>,
    gu_su: Vec<f64>,
    dn_w_q: Vec<f64>,
    dn_s: Vec<f64>,
    dn_su: Vec<f64>,
}

impl Dl1SplitOracle {
    #[allow(clippy::too_many_arguments)]
    fn forward_f64(
        &self,
        x_in: &[f64],
        rows: usize,
        ids: &[u32],
        weights: &[f32],
        topk: usize,
        gate_cap: f64,
        up_cap: f64,
    ) -> Vec<f64> {
        let (h, inter) = (self.hidden, self.inter);
        let mut x_rot = vec![0.0f64; rows * h];
        for r in 0..rows {
            for k in 0..h {
                x_rot[r * h + k] = x_in[r * h + k] * self.gu_su[k];
            }
        }
        full_row_rotate_f64(&mut x_rot, h);
        for v in &mut x_rot {
            *v = f16_round_f64(*v);
        }

        let gu_n_split = (self.gu_counts[0] + self.gu_counts[1]) as usize;
        let dn_n_split = (self.dn_counts[0] + self.dn_counts[1]) as usize;
        let _ = (gu_n_split, dn_n_split, self.t4_codec);

        let mut out = vec![0.0f64; rows * h];
        for r in 0..rows {
            let xr = &x_rot[r * h..(r + 1) * h];
            for k_idx in 0..topk {
                let slot = r * topk + k_idx;
                let e = ids[slot] as usize;
                let wt = f64::from(weights[slot]);

                // gate_up matmul (`gu_w_q` already includes +0.5 only for T8/T6, 0.0 for DL1).
                let gu_row_base = e * (2 * inter) * h;
                let gu_s_e = &self.gu_s[e * (2 * inter)..(e + 1) * (2 * inter)];
                let mut gu = vec![0.0f64; 2 * inter];
                for n in 0..(2 * inter) {
                    let wr = &self.gu_w_q[gu_row_base + n * h..gu_row_base + (n + 1) * h];
                    let mut acc = 0.0f64;
                    for k in 0..h {
                        acc += xr[k] * wr[k];
                    }
                    gu[n] = gu_s_e[n] * acc;
                }

                // Soft-capped SwiGLU + per-expert down_su + Q rotation + F16 round.
                let dn_su_e = &self.dn_su[e * inter..(e + 1) * inter];
                let mut mid = vec![0.0f64; inter];
                for j in 0..inter {
                    let g = gu[2 * j];
                    let u = gu[2 * j + 1];
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let gc = if gate_cap > 0.0 {
                        (g / gate_cap).tanh() * gate_cap
                    } else {
                        g
                    };
                    let uc = if up_cap > 0.0 {
                        (u / up_cap).tanh() * up_cap
                    } else {
                        u
                    };
                    mid[j] = gc * sig * uc * dn_su_e[j];
                }
                full_row_rotate_f64(&mut mid, inter);
                for v in &mut mid {
                    *v = f16_round_f64(*v);
                }

                // down matmul.
                let dn_row_base = e * h * inter;
                let dn_s_e = &self.dn_s[e * h..(e + 1) * h];
                for n in 0..h {
                    let wr = &self.dn_w_q[dn_row_base + n * inter..dn_row_base + (n + 1) * inter];
                    let mut acc = 0.0f64;
                    for k in 0..inter {
                        acc += mid[k] * wr[k];
                    }
                    out[r * h + n] += wt * dn_s_e[n] * acc;
                }
            }
        }
        out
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

fn build_mixed_dl1_proj(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    counts: [u32; 4],
    t4_codec: BaseExpertCodec,
    t3_codec: Option<BaseExpertCodec>,
    k: u32,
    n: u32,
) -> (HrnaxSplitProj<MetalBackend>, Vec<f64>, Vec<f64>) {
    let [n8, n6, n4, n3] = counts;
    let e_tot = (n8 + n6 + n4 + n3) as usize;
    let (ku, nu) = (k as usize, n as usize);
    let rb4 = t4_codec.row_bytes(u64::from(k)) as usize;
    let rb3 = t3_codec.map_or(0, |c| c.row_bytes(u64::from(k)) as usize);

    let mut w8_bytes = Vec::with_capacity(n8 as usize * nu * ku);
    let mut w6_hi_bytes = Vec::with_capacity(n6 as usize * nu * (ku / 2));
    let mut w6_lo_bytes = Vec::with_capacity(n6 as usize * nu * (ku / 4));
    let mut w4_bytes = Vec::with_capacity(n4 as usize * nu * rb4);
    let mut w3_bytes = Vec::with_capacity(n3 as usize * nu * rb3);

    let mut w_q_all = Vec::with_capacity(e_tot * nu * ku);
    let mut s_all = Vec::with_capacity(e_tot * nu);

    for e in 0..e_tot {
        if e < n8 as usize {
            let w_f64: Vec<f64> = (0..nu * ku).map(|_| rng.normal_f64() * 0.04).collect();
            let (q, s) = quantize_row_i8(&w_f64, nu, ku);
            w8_bytes.extend(q.iter().map(|&v| v as u8));
            w_q_all.extend(q.iter().map(|&v| f64::from(v) + 0.5));
            s_all.extend(s.iter().map(|&v| f64::from(v)));
        } else if e < (n8 + n6) as usize {
            let w_f64: Vec<f64> = (0..nu * ku).map(|_| rng.normal_f64() * 0.04).collect();
            let (q_hi, q_lo, s) = quantize_row_t6(&w_f64, nu, ku);
            let (bh, bl) = pack_t6_le(&q_hi, &q_lo);
            w6_hi_bytes.extend_from_slice(&bh);
            w6_lo_bytes.extend_from_slice(&bl);
            for (&qh, &ql) in q_hi.iter().zip(q_lo.iter()) {
                let q6 = 4 * i16::from(qh) + i16::from(ql);
                w_q_all.push(f64::from(q6) + 0.5);
            }
            s_all.extend(s.iter().map(|&v| f64::from(v)));
        } else if e < (n8 + n6 + n4) as usize {
            let bytes = rand_bytes(rng, nu * rb4);
            let s_f64: Vec<f64> = (0..nu)
                .map(|_| f16_round_f64(0.001 + 0.001 * (rng.uniform_f64())))
                .collect();
            for row_idx in 0..nu {
                let row_b = &bytes[row_idx * rb4..(row_idx + 1) * rb4];
                let q = unpack_dl1_row_i8(t4_codec, row_b, ku);
                w_q_all.extend(q.iter().map(|&v| f64::from(v)));
            }
            w4_bytes.extend_from_slice(&bytes);
            s_all.extend_from_slice(&s_f64);
        } else {
            let c3 = t3_codec.expect("t3_codec required");
            let bytes = rand_bytes(rng, nu * rb3);
            let s_f64: Vec<f64> = (0..nu)
                .map(|_| f16_round_f64(0.001 + 0.001 * (rng.uniform_f64())))
                .collect();
            for row_idx in 0..nu {
                let row_b = &bytes[row_idx * rb3..(row_idx + 1) * rb3];
                let q = unpack_dl1_row_i8(c3, row_b, ku);
                w_q_all.extend(q.iter().map(|&v| f64::from(v)));
            }
            w3_bytes.extend_from_slice(&bytes);
            s_all.extend_from_slice(&s_f64);
        }
    }

    let proj = HrnaxSplitProj {
        counts,
        w_t8: (n8 > 0).then(|| common::upload_bytes(b, Elem::U8, &w8_bytes)),
        w_t6_hi: (n6 > 0).then(|| common::upload_bytes(b, Elem::U8, &w6_hi_bytes)),
        w_t6_lo: (n6 > 0).then(|| common::upload_bytes(b, Elem::U8, &w6_lo_bytes)),
        w_t4: (n4 > 0).then(|| common::upload_bytes(b, Elem::U8, &w4_bytes)),
        w_t3: (n3 > 0).then(|| common::upload_bytes(b, Elem::U8, &w3_bytes)),
        t4_codec,
        t3_codec,
        s: common::upload_bytes(b, Elem::F16, &encode_f16_le(&s_all)),
    };
    proj.check(e_tot as u32, k, n)
        .expect("valid dl1 split proj");
    (proj, w_q_all, s_all)
}

#[allow(clippy::too_many_arguments)]
fn build_mixed_dl1_bank(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    gu_counts: [u32; 4],
    dn_counts: [u32; 4],
    t4_codec: BaseExpertCodec,
    t3_codec: Option<BaseExpertCodec>,
    hidden: u32,
    inter: u32,
) -> (HrnaxSplitExpertBank<MetalBackend>, Dl1SplitOracle) {
    let experts = gu_counts[0] + gu_counts[1] + gu_counts[2] + gu_counts[3];
    let (gu_proj, gu_w_q, gu_s) =
        build_mixed_dl1_proj(b, rng, gu_counts, t4_codec, t3_codec, hidden, 2 * inter);
    let (dn_proj, dn_w_q, dn_s) =
        build_mixed_dl1_proj(b, rng, dn_counts, t4_codec, t3_codec, inter, hidden);
    let gu_su = common::rand_su_f64(rng, hidden as usize);
    let dn_su = common::rand_su_f64(rng, experts as usize * inter as usize);

    let bank = HrnaxSplitExpertBank {
        experts,
        hidden,
        inter,
        gate_up: gu_proj,
        gate_up_su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&gu_su)),
        down: dn_proj,
        down_su: common::upload_bytes(b, Elem::F16, &encode_f16_le(&dn_su)),
    };
    bank.check().expect("valid dl1 bank");
    let oracle = Dl1SplitOracle {
        hidden: hidden as usize,
        inter: inter as usize,
        gu_counts,
        dn_counts,
        t4_codec,
        gu_w_q,
        gu_s,
        gu_su,
        dn_w_q,
        dn_s,
        dn_su,
    };
    (bank, oracle)
}

#[test]
fn dl1_split_moe_decode_0ulp_nax_prefill_and_simd_fallback_parity() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    let k_simd = common::kernels(&b, Some(HwClass::Simd));

    let hidden = 512u32;
    let inter = 256u32;
    let gu_counts = [2u32, 2, 4, 0];
    let dn_counts = [1u32, 3, 4, 0];
    let experts = 8u32;
    let topk = 4u32;

    for (seed_off, codec) in [
        (1u64, BaseExpertCodec::Dl1_4b),
        (2u64, BaseExpertCodec::Dl1_3b),
        (3u64, BaseExpertCodec::Dl1_2b),
    ] {
        let mut rng = SplitMix64::new(0xD110_0000 + seed_off);
        let (bank, oracle) = build_mixed_dl1_bank(
            &b, &mut rng, gu_counts, dn_counts, codec, None, hidden, inter,
        );

        // 1. M=1 decode vs M=8 bucketed verify (row 0 uses identical routing [0, 2, 4, 7] covering T8/T6/DL1).
        let rows_m8 = 8usize;
        let x8_f32 = common::rand_normal_f32(&mut rng, rows_m8 * hidden as usize, 0.45);
        let x8_f64 = common::round_elem_f64(Elem::BF16, &x8_f32);
        let x1_f64 = x8_f64[..hidden as usize].to_vec();

        let mut ids8 = Vec::with_capacity(rows_m8 * topk as usize);
        let mut wts8 = Vec::with_capacity(rows_m8 * topk as usize);
        let base_ids = [0u32, 2, 4, 7];
        for r in 0..rows_m8 {
            for (t, &base_e) in base_ids.iter().enumerate() {
                let e = if r == 0 {
                    base_e
                } else {
                    // Intentional collisions across all 3 tiers (including DL1 experts 4..7).
                    ((r * 3 + t * 2) as u32) % experts
                };
                ids8.push(e);
                wts8.push(1.0 / (topk as f32));
            }
        }
        let ids1 = ids8[..topk as usize].to_vec();
        let wts1 = wts8[..topk as usize].to_vec();

        let want1 = oracle.forward_f64(&x1_f64, 1, &ids1, &wts1, topk as usize, 4.0, 25.0);
        let want8 = oracle.forward_f64(&x8_f64, rows_m8, &ids8, &wts8, topk as usize, 4.0, 25.0);

        let x1_v = common::upload_f32(&b, Elem::BF16, &x8_f32[..hidden as usize]);
        let ids1_v = common::upload_u32(&b, &ids1);
        let wts1_v = common::upload_f32(&b, Elem::F32, &wts1);
        let out1_v = common::alloc_out(&b, Elem::F32, hidden as usize);
        let mut batch = b.begin();
        k_nax
            .routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &x1_v,
                    rows: 1,
                    ids: &ids1_v,
                    weights: &wts1_v,
                    topk,
                    gate_cap: 4.0,
                    up_cap: 25.0,
                    out: &out1_v,
                },
                Phase::Decode,
            )
            .expect("dl1 m=1 decode");
        b.wait(b.commit(batch)).unwrap();
        let got1 = common::read_f32(&b, &out1_v);
        let err1 = common::rel_rms(&got1, &want1);
        assert!(err1 < 1e-3, "{codec:?} M=1 rel_rms={err1:.6}");

        let x8_v = common::upload_f32(&b, Elem::BF16, &x8_f32);
        let ids8_v = common::upload_u32(&b, &ids8);
        let wts8_v = common::upload_f32(&b, Elem::F32, &wts8);
        let out8_v = common::alloc_out(&b, Elem::F32, rows_m8 * hidden as usize);
        let mut batch = b.begin();
        k_nax
            .routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &x8_v,
                    rows: rows_m8 as u32,
                    ids: &ids8_v,
                    weights: &wts8_v,
                    topk,
                    gate_cap: 4.0,
                    up_cap: 25.0,
                    out: &out8_v,
                },
                Phase::Decode,
            )
            .expect("dl1 m=8 bucket decode");
        b.wait(b.commit(batch)).unwrap();
        let got8 = common::read_f32(&b, &out8_v);
        let err8 = common::rel_rms(&got8, &want8);
        assert!(err8 < 1e-3, "{codec:?} M=8 rel_rms={err8:.6}");

        // Strict 0-ULP bit-for-bit equality on row 0 between M=1 and M=8!
        for c in 0..hidden as usize {
            assert_eq!(
                got1[c].to_bits(),
                got8[c].to_bits(),
                "{codec:?} 0-ULP mismatch at col {c}: m1={} m8={}",
                got1[c],
                got8[c]
            );
        }

        // 2. Prefill M=64 on Metal 4 NAX (hits DL1 double-buffered TG int8 unpack + matmul2d).
        let rows_p = 64usize;
        let xp_f32 = common::rand_normal_f32(&mut rng, rows_p * hidden as usize, 0.45);
        let xp_f64 = common::round_elem_f64(Elem::BF16, &xp_f32);
        let mut idsp = Vec::with_capacity(rows_p * topk as usize);
        let mut wtsp = Vec::with_capacity(rows_p * topk as usize);
        for r in 0..rows_p {
            // Bias most slots toward DL1 experts [4..7] so tiles reach >= 16..32 rows!
            let row_ids = if r % 5 == 0 {
                [0u32, 2, 4, 7]
            } else {
                [4u32, 5, 6, 7]
            };
            for &e in &row_ids {
                idsp.push(e);
                wtsp.push(0.25);
            }
        }
        let wantp = oracle.forward_f64(&xp_f64, rows_p, &idsp, &wtsp, topk as usize, 4.0, 25.0);

        let xp_v = common::upload_f32(&b, Elem::BF16, &xp_f32);
        let idsp_v = common::upload_u32(&b, &idsp);
        let wtsp_v = common::upload_f32(&b, Elem::F32, &wtsp);
        let outp_nax_v = common::alloc_out(&b, Elem::F32, rows_p * hidden as usize);
        let mut batch = b.begin();
        k_nax
            .routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &xp_v,
                    rows: rows_p as u32,
                    ids: &idsp_v,
                    weights: &wtsp_v,
                    topk,
                    gate_cap: 4.0,
                    up_cap: 25.0,
                    out: &outp_nax_v,
                },
                Phase::Prefill,
            )
            .expect("dl1 m=64 NAX prefill");
        b.wait(b.commit(batch)).unwrap();
        let gotp_nax = common::read_f32(&b, &outp_nax_v);
        let errp_nax = common::rel_rms(&gotp_nax, &wantp);
        assert!(
            errp_nax < 2e-3,
            "{codec:?} M=64 NAX prefill rel_rms={errp_nax:.6}"
        );

        // 3. Prefill HwClass::Simd fallback on first 16 rows.
        let rows_s = 16usize;
        let xs_v = common::upload_f32(&b, Elem::BF16, &xp_f32[..rows_s * hidden as usize]);
        let idss_v = common::upload_u32(&b, &idsp[..rows_s * topk as usize]);
        let wtss_v = common::upload_f32(&b, Elem::F32, &wtsp[..rows_s * topk as usize]);
        let outs_v = common::alloc_out(&b, Elem::F32, rows_s * hidden as usize);
        let mut batch = b.begin();
        k_simd
            .routed_split(
                &mut batch,
                &bank,
                &HrnaxRouted {
                    x: &xs_v,
                    rows: rows_s as u32,
                    ids: &idss_v,
                    weights: &wtss_v,
                    topk,
                    gate_cap: 4.0,
                    up_cap: 25.0,
                    out: &outs_v,
                },
                Phase::Prefill,
            )
            .expect("dl1 m=16 Simd fallback");
        b.wait(b.commit(batch)).unwrap();
        let gots = common::read_f32(&b, &outs_v);
        let errs = common::rel_rms(&gots, &wantp[..rows_s * hidden as usize]);
        assert!(errs < 1e-3, "{codec:?} M=16 SIMD prefill rel_rms={errs:.6}");
    }
}

#[test]
fn dl1_python_bitstream_exact_rust_and_metal_parity() {
    // Exact byte vectors packed by Python `tools/hrnax/direct_l1_trellis.py::quantize_dl1_rtn_np`.
    let vecs: [(BaseExpertCodec, u16, i64, &[u8]); 3] = [
        (
            BaseExpertCodec::Dl1_4b,
            0x15a5,
            1826,
            &[
                99, 222, 202, 18, 42, 19, 237, 74, 41, 41, 121, 246, 66, 121, 100, 168, 101, 73,
                152, 21, 75, 34, 185, 173, 193, 156, 112, 133, 241, 106, 46, 87, 15, 39, 83, 124,
                218, 49, 56, 118, 86, 169, 6, 90, 254, 132, 70, 210, 248, 241, 42, 201, 230, 200,
                46, 2, 157, 171, 154, 85, 9, 71, 116, 188, 81, 218, 17, 252, 67, 13, 7, 146, 158,
                35, 235, 93, 91, 206, 4, 91, 31, 214, 235, 43, 249, 83, 61, 26, 124, 124, 224, 228,
                133, 32, 241, 229, 135, 235, 59, 135, 125, 101, 85, 118, 236, 16, 5, 124, 162, 0,
                38, 195, 149, 26, 221, 158, 203, 82, 169, 181, 64, 58, 35, 247, 118, 134, 120, 185,
            ],
        ),
        (
            BaseExpertCodec::Dl1_3b,
            0x162f,
            -2581,
            &[
                49, 134, 147, 11, 89, 6, 174, 194, 48, 54, 94, 1, 150, 88, 117, 164, 109, 7, 194,
                130, 100, 34, 101, 64, 136, 193, 103, 100, 8, 158, 42, 158, 49, 41, 149, 247, 16,
                196, 205, 196, 249, 218, 192, 10, 129, 112, 57, 249, 139, 220, 241, 93, 138, 118,
                12, 60, 62, 94, 27, 109, 181, 14, 95, 94, 86, 212, 193, 176, 34, 244, 101, 39, 101,
                153, 14, 114, 41, 137, 199, 248, 236, 3, 4, 140, 101, 91, 130, 168, 31, 38, 25, 73,
                159, 89, 29, 144,
            ],
        ),
        (
            BaseExpertCodec::Dl1_2b,
            0x16e2,
            22350,
            &[
                35, 226, 60, 212, 200, 95, 76, 165, 228, 184, 100, 55, 100, 57, 120, 14, 204, 249,
                209, 174, 11, 136, 172, 18, 97, 92, 83, 190, 69, 6, 197, 57, 169, 102, 81, 234,
                122, 28, 92, 75, 41, 149, 237, 58, 113, 153, 181, 157, 40, 245, 94, 126, 16, 241,
                115, 98, 97, 214, 100, 223, 126, 107, 150, 83,
            ],
        ),
    ];

    let b = common::backend();
    let k = common::kernels(&b, None);
    let x_vals: Vec<f32> = (0..256).map(|i| ((i + 1) as f32) * 0.125).collect();
    let x_f64 = common::round_elem_f64(Elem::F16, &x_vals);

    for (codec, s_bits, want_hash, row_bytes) in vecs {
        // 1. CPU Rust reference matches Python weighted sum hash exact.
        let q = unpack_dl1_row_i8(codec, row_bytes, 256);
        let got_hash: i64 = q
            .iter()
            .enumerate()
            .map(|(i, &v)| ((i as i64) + 1) * i64::from(v))
            .sum();
        assert_eq!(
            got_hash, want_hash,
            "{codec:?} Python->Rust unpack mismatch"
        );

        let s_f64 = f16_bits_to_f64(s_bits);
        let want_oracle = matmul_dl1_row_f64(codec, &x_f64, row_bytes, &[s_f64], 1, 1, 256);
        let want_val = (0.125 * s_f64) * (want_hash as f64);
        assert!((want_oracle[0] - want_val).abs() < 1e-9);

        // 2. Metal GPU `split_moe_m1_proj` (`n8=0, n6=0, n4=1, k=256, n=1`) decodes identically!
        let proj = HrnaxSplitProj {
            counts: [0, 0, 1, 0],
            w_t8: None,
            w_t6_hi: None,
            w_t6_lo: None,
            w_t4: Some(common::upload_bytes(&b, Elem::U8, row_bytes)),
            w_t3: None,
            t4_codec: codec,
            t3_codec: None,
            s: common::upload_bytes(&b, Elem::F16, &s_bits.to_le_bytes()),
        };
        proj.check(1, 256, 1).unwrap();
        let x_v = common::upload_f32(&b, Elem::F16, &x_vals);
        let c_v = common::upload_f32(&b, Elem::F32, &[999.0]); // Poisoned `c` verifies Direct-L1 NEVER adds +c!
        let ids_v = common::upload_u32(&b, &[0]);
        let out_v = common::alloc_out(&b, Elem::F32, 1);
        let mut batch = b.begin();
        k.split_moe_m1_proj(
            &mut batch, &proj, &x_v, &c_v, &ids_v, 1, 256, 1, false, &out_v,
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got = common::read_f32(&b, &out_v)[0];
        let diff = (f64::from(got) - want_oracle[0]).abs();
        assert!(
            diff < 1e-4,
            "{codec:?} Python->Metal mismatch: got={got} want={} diff={diff}",
            want_oracle[0]
        );
    }
}

#[test]
fn dl1_four_tier_t8_t6_dl1_4b_dl1_3b_0ulp_and_nax_prefill_parity() {
    let b = common::backend();
    let k_nax = common::kernels(&b, None);
    let hidden = 512u32;
    let inter = 256u32;
    let gu_counts = [1u32, 1, 2, 2];
    let dn_counts = [1u32, 1, 2, 2];
    let experts = 6u32;
    let topk = 4u32;

    let mut rng = SplitMix64::new(0x471E_0001);
    let (bank, oracle) = build_mixed_dl1_bank(
        &b,
        &mut rng,
        gu_counts,
        dn_counts,
        BaseExpertCodec::Dl1_4b,
        Some(BaseExpertCodec::Dl1_3b),
        hidden,
        inter,
    );

    // 1. M=1 vs M=4 (covering T8=0, T6=1, dl1_4b=2, dl1_3b=5).
    let rows_m4 = 4usize;
    let x4_f32 = common::rand_normal_f32(&mut rng, rows_m4 * hidden as usize, 0.45);
    let x4_f64 = common::round_elem_f64(Elem::BF16, &x4_f32);
    let mut ids4 = Vec::with_capacity(rows_m4 * topk as usize);
    let mut wts4 = Vec::with_capacity(rows_m4 * topk as usize);
    for r in 0..rows_m4 {
        let row = if r == 0 {
            [0u32, 1, 2, 5]
        } else {
            [(r as u32) % experts, ((r + 1) as u32) % experts, 3, 4]
        };
        for &e in &row {
            ids4.push(e);
            wts4.push(0.25);
        }
    }
    let want1 = oracle.forward_f64(
        &x4_f64[..hidden as usize],
        1,
        &ids4[..topk as usize],
        &wts4[..topk as usize],
        topk as usize,
        4.0,
        25.0,
    );
    let want4 = oracle.forward_f64(&x4_f64, rows_m4, &ids4, &wts4, topk as usize, 4.0, 25.0);

    let x1_v = common::upload_f32(&b, Elem::BF16, &x4_f32[..hidden as usize]);
    let ids1_v = common::upload_u32(&b, &ids4[..topk as usize]);
    let wts1_v = common::upload_f32(&b, Elem::F32, &wts4[..topk as usize]);
    let out1_v = common::alloc_out(&b, Elem::F32, hidden as usize);
    let mut batch = b.begin();
    k_nax
        .routed_split(
            &mut batch,
            &bank,
            &HrnaxRouted {
                x: &x1_v,
                rows: 1,
                ids: &ids1_v,
                weights: &wts1_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out1_v,
            },
            Phase::Decode,
        )
        .expect("4-tier M=1");
    b.wait(b.commit(batch)).unwrap();

    let x4_v = common::upload_f32(&b, Elem::BF16, &x4_f32);
    let ids4_v = common::upload_u32(&b, &ids4);
    let wts4_v = common::upload_f32(&b, Elem::F32, &wts4);
    let out4_v = common::alloc_out(&b, Elem::F32, rows_m4 * hidden as usize);
    let mut batch = b.begin();
    k_nax
        .routed_split(
            &mut batch,
            &bank,
            &HrnaxRouted {
                x: &x4_v,
                rows: rows_m4 as u32,
                ids: &ids4_v,
                weights: &wts4_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out4_v,
            },
            Phase::Decode,
        )
        .expect("4-tier M=4");
    b.wait(b.commit(batch)).unwrap();

    let got1 = common::read_f32(&b, &out1_v);
    let got4 = common::read_f32(&b, &out4_v);
    assert!(common::rel_rms(&got1, &want1) < 1e-3);
    assert!(common::rel_rms(&got4, &want4) < 1e-3);
    for c in 0..hidden as usize {
        assert_eq!(
            got1[c].to_bits(),
            got4[c].to_bits(),
            "0-ULP mismatch at {c}"
        );
    }

    // 2. Prefill M=32 NAX exercising both dl1_4b and dl1_3b tiles.
    let rows_p = 32usize;
    let xp_f32 = common::rand_normal_f32(&mut rng, rows_p * hidden as usize, 0.45);
    let xp_f64 = common::round_elem_f64(Elem::BF16, &xp_f32);
    let mut idsp = Vec::with_capacity(rows_p * topk as usize);
    let mut wtsp = Vec::with_capacity(rows_p * topk as usize);
    for _ in 0..rows_p {
        for &e in &[0u32, 1, 2, 5] {
            idsp.push(e);
            wtsp.push(0.25);
        }
    }
    let wantp = oracle.forward_f64(&xp_f64, rows_p, &idsp, &wtsp, topk as usize, 4.0, 25.0);
    let xp_v = common::upload_f32(&b, Elem::BF16, &xp_f32);
    let idsp_v = common::upload_u32(&b, &idsp);
    let wtsp_v = common::upload_f32(&b, Elem::F32, &wtsp);
    let outp_v = common::alloc_out(&b, Elem::F32, rows_p * hidden as usize);
    let mut batch = b.begin();
    k_nax
        .routed_split(
            &mut batch,
            &bank,
            &HrnaxRouted {
                x: &xp_v,
                rows: rows_p as u32,
                ids: &idsp_v,
                weights: &wtsp_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &outp_v,
            },
            Phase::Prefill,
        )
        .expect("4-tier M=32 NAX");
    b.wait(b.commit(batch)).unwrap();
    let gotp = common::read_f32(&b, &outp_v);
    assert!(common::rel_rms(&gotp, &wantp) < 2e-3);

    // 3. Mandatory Track 1 safety guard: with `FERRO_PREFILL_INT8=1` (`with_prefill_int8(true)`),
    //    `nslots = 128 >= 64` on Direct-L1 4-tier must fall back to FP16-act NAX and match bit-for-bit.
    let k_nax_i8 = common::kernels(&b, None).with_prefill_int8(true);
    let outp_i8_v = common::alloc_out(&b, Elem::F32, rows_p * hidden as usize);
    let mut batch = b.begin();
    k_nax_i8
        .routed_split(
            &mut batch,
            &bank,
            &HrnaxRouted {
                x: &xp_v,
                rows: rows_p as u32,
                ids: &idsp_v,
                weights: &wtsp_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &outp_i8_v,
            },
            Phase::Prefill,
        )
        .expect("4-tier M=32 NAX prefill_int8 fallback");
    b.wait(b.commit(batch)).unwrap();
    let gotp_i8 = common::read_f32(&b, &outp_i8_v);
    assert_eq!(gotp_i8.len(), gotp.len());
    for (idx, (&a, &b_val)) in gotp_i8.iter().zip(gotp.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b_val.to_bits(),
            "prefill_int8 fallback diverged at {idx}: {a} vs {b_val}"
        );
    }
}

#[test]
fn dl1_3tier_prefill_int8_falls_back_to_exact_fp16_nax_parity() {
    let b = common::backend();
    let hidden = 512u32;
    let inter = 256u32;
    let topk = 4u32;
    let gu_counts = [1u32, 1, 4, 0];
    let dn_counts = [1u32, 1, 4, 0];
    let mut rng = SplitMix64::new(0xD101_8888);
    let (bank, oracle) = build_mixed_dl1_bank(
        &b,
        &mut rng,
        gu_counts,
        dn_counts,
        BaseExpertCodec::Dl1_4b,
        None,
        hidden,
        inter,
    );

    let k_nax = common::kernels(&b, None).with_prefill_int8(false);
    let k_nax_i8 = common::kernels(&b, None).with_prefill_int8(true);

    let rows_p = 32usize;
    let xp_f32 = common::rand_normal_f32(&mut rng, rows_p * hidden as usize, 0.45);
    let xp_f64 = common::round_elem_f64(Elem::BF16, &xp_f32);
    let mut idsp = Vec::with_capacity(rows_p * topk as usize);
    let mut wtsp = Vec::with_capacity(rows_p * topk as usize);
    for _ in 0..rows_p {
        for &e in &[0u32, 1, 2, 5] {
            idsp.push(e);
            wtsp.push(0.25);
        }
    }
    let wantp = oracle.forward_f64(&xp_f64, rows_p, &idsp, &wtsp, topk as usize, 4.0, 25.0);
    let xp_v = common::upload_f32(&b, Elem::BF16, &xp_f32);
    let idsp_v = common::upload_u32(&b, &idsp);
    let wtsp_v = common::upload_f32(&b, Elem::F32, &wtsp);

    let out_fp16 = common::alloc_out(&b, Elem::F32, rows_p * hidden as usize);
    let mut batch = b.begin();
    k_nax
        .routed_split(
            &mut batch,
            &bank,
            &HrnaxRouted {
                x: &xp_v,
                rows: rows_p as u32,
                ids: &idsp_v,
                weights: &wtsp_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out_fp16,
            },
            Phase::Prefill,
        )
        .expect("3-tier M=32 NAX fp16");
    b.wait(b.commit(batch)).unwrap();

    let out_i8 = common::alloc_out(&b, Elem::F32, rows_p * hidden as usize);
    let mut batch = b.begin();
    k_nax_i8
        .routed_split(
            &mut batch,
            &bank,
            &HrnaxRouted {
                x: &xp_v,
                rows: rows_p as u32,
                ids: &idsp_v,
                weights: &wtsp_v,
                topk,
                gate_cap: 4.0,
                up_cap: 25.0,
                out: &out_i8,
            },
            Phase::Prefill,
        )
        .expect("3-tier M=32 NAX prefill_int8 fallback");
    b.wait(b.commit(batch)).unwrap();

    let got_fp16 = common::read_f32(&b, &out_fp16);
    let got_i8 = common::read_f32(&b, &out_i8);
    assert!(common::rel_rms(&got_fp16, &wantp) < 2e-3);
    assert_eq!(got_i8.len(), got_fp16.len());
    for (idx, (&a, &b_val)) in got_i8.iter().zip(got_fp16.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b_val.to_bits(),
            "3-tier prefill_int8 fallback diverged at {idx}: {a} vs {b_val}"
        );
    }
}
